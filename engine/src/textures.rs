use ash::vk;
use half::f16;
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::mem::{full_mip_count, mip_extent, GpuBuffer, GpuImage};
use crate::sparse_tex::{
    pack_rect, tile_rect, FrameUpdate, LevelBind, LevelEvict, Registration, SparseTexConfig, SparseTextureManager,
    TexFormat, TextureDesc, TextureId, TextureLayout, TileBind, TileEvict, PAGE_BYTES,
};
use crate::vk_ctx::VkContext;

/// Textures smaller than this on either side stay uncompressed (BC blocks would cost more than they save, and tiny
/// textures are often UI / ramp lookups where 4x4 block artefacts show).
pub const BC_MIN_SIDE: u32 = 256;

/// `ROSTRUM_RT_TEX_COMPRESS`: unset or anything but `0` / `false` / `off` = compress sampled textures (BC7 / BC6H)
/// on GPUs with BC support. Read once per process, so A/B quality checks are one environment variable.
pub fn compression_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ROSTRUM_RT_TEX_COMPRESS") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

/// What a texture holds, for its format and mip filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexKind {
    /// Colour data stored sRGB-encoded (base colour, emission): R8G8B8A8_SRGB / BC7_SRGB, mips filtered in linear.
    pub srgb: bool,
    /// A tangent-space normal map: linear (never sRGB), mips renormalised so they don't shorten.
    pub normal_map: bool,
}

impl TexKind {
    /// FFI flags: bit 0 = sRGB colour (`RT_TEX_SRGB`), bit 1 = normal map (`RT_TEX_NORMAL_MAP`, wins over sRGB).
    pub fn from_flags(flags: i32) -> Self {
        let normal_map = (flags & 2) != 0;
        Self { srgb: (flags & 1) != 0 && !normal_map, normal_map }
    }
}

pub struct GpuTexture {
    pub image: GpuImage,
}

impl GpuTexture {
    pub fn from_rgba8(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        srgb: bool,
    ) -> Result<Self, String> {
        Self::from_rgba8_kind(ctx, width, height, rgba, TexKind { srgb, normal_map: false })
    }

    /// An 8-bit sampled texture with its full mip chain: BC7 (sRGB for colour, UNORM for data / normal maps) when
    /// compression is on, the GPU has BC and both sides are >= BC_MIN_SIDE; else RGBA8 with GPU-blitted mips
    /// (CPU-filtered for normal maps, which need renormalising). A 1 x 1 texture is one level.
    pub fn from_rgba8_kind(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        kind: TexKind,
    ) -> Result<Self, String> {
        Self::from_rgba8_kind_stamped(ctx, width, height, rgba, kind, None)
    }

    /// [`Self::from_rgba8_kind`], also recording the alias `stamp` (tex_cache::TexStamp::key) -> the chain's TexKey
    /// when the chain goes through the disk cache, so the next load of the same file can skip decode and hash
    /// ([`Self::from_cached_chain`]).
    pub fn from_rgba8_kind_stamped(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        kind: TexKind,
        stamp: Option<u128>,
    ) -> Result<Self, String> {
        let need = (width as usize) * (height as usize) * 4;
        if width == 0 || height == 0 || rgba.len() < need {
            return Err(format!("rgba8 texture {width}x{height}: {} bytes, need {need}", rgba.len()));
        }
        fitted(
            ctx.max_image_side,
            (width, height, &rgba[..need]),
            |w, h, px| half_rgba8(w, h, px, kind),
            |w, h, px, whole| Self::rgba8_whole(ctx, w, h, px, kind, stamp.filter(|_| whole)),
        )
    }

    /// An 8-bit picture this device takes as it is.
    fn rgba8_whole(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        kind: TexKind,
        stamp: Option<u128>,
    ) -> Result<Self, String> {
        let mips = full_mip_count(width, height);
        match route_rgba8(ctx, width, height, kind) {
            Route::Cpu(format) if is_bc(format) => {
                let blocks = cached_chain(rgba, width, height, format, kind, stamp, || {
                    mip_chain_rgba8(width, height, rgba, kind)
                        .iter()
                        .map(|(w, h, px)| {
                            encode_blocks(*w, *h, |bx, by| bc7_mode6_block(&gather_rgba8(px, *w, *h, bx, by)))
                        })
                        .collect()
                });
                Self::upload_levels(ctx, width, height, format, &blocks)
            }
            Route::Single(format) => Self::upload_levels(ctx, width, height, format, &[rgba.to_vec()]),
            Route::Cpu(format) => {
                let levels = cached_chain(rgba, width, height, format, kind, stamp, || {
                    mip_chain_rgba8(width, height, rgba, kind).into_iter().map(|l| l.2).collect()
                });
                Self::upload_levels(ctx, width, height, format, &levels)
            }
            Route::GpuMips(format) => Self::upload_gpu_mips(ctx, width, height, format, rgba, mips),
        }
    }

    /// The dome's equirectangular HDRI: one level, full f32 (its importance-sampling tables read texel for texel).
    pub fn from_rgba32f(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[f32],
    ) -> Result<Self, String> {
        Self::from_rgba32f_bytes(ctx, width, height, bytemuck::cast_slice(rgba))
    }

    /// [`Self::from_rgba32f`] of the same pixels as little-endian bytes (16 a pixel), e.g. read from a cache file.
    pub fn from_rgba32f_bytes(ctx: &VkContext, width: u32, height: u32, bytes: &[u8]) -> Result<Self, String> {
        let need = (width as usize) * (height as usize) * 16;
        if bytes.len() < need {
            return Err(format!("RGBA32F {width}x{height}: {} bytes, need {need}", bytes.len()));
        }
        Self::upload_levels(ctx, width, height, vk::Format::R32G32B32A32_SFLOAT, &[bytes[..need].to_vec()])
    }

    /// A high-dynamic-range sampled texture (linear floats): BC6H (unsigned: negatives clamp to 0) when compression
    /// applies, else RGBA16F; full mip chain either way.
    pub fn from_rgba32f_kind(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[f32],
        kind: TexKind,
    ) -> Result<Self, String> {
        Self::from_rgba32f_kind_stamped(ctx, width, height, rgba, kind, None)
    }

    /// [`Self::from_rgba32f_kind`], also recording the alias `stamp` -> the chain's TexKey (as
    /// [`Self::from_rgba8_kind_stamped`]).
    pub fn from_rgba32f_kind_stamped(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[f32],
        kind: TexKind,
        stamp: Option<u128>,
    ) -> Result<Self, String> {
        let need = (width as usize) * (height as usize) * 4;
        if width == 0 || height == 0 || rgba.len() < need {
            return Err(format!("float texture {width}x{height}: {} floats, need {need}", rgba.len()));
        }
        fitted(
            ctx.max_image_side,
            (width, height, &rgba[..need]),
            |w, h, px| half_f32(w, h, px, kind),
            |w, h, px, whole| Self::f32_whole(ctx, w, h, px, kind, stamp.filter(|_| whole)),
        )
    }

    /// A float picture this device takes as it is.
    fn f32_whole(
        ctx: &VkContext,
        width: u32,
        height: u32,
        rgba: &[f32],
        kind: TexKind,
        stamp: Option<u128>,
    ) -> Result<Self, String> {
        let mips = full_mip_count(width, height);
        let src_bytes: &[u8] = bytemuck::cast_slice(rgba);
        let to_half = |px: &[f32]| -> Vec<u8> {
            let h: Vec<u16> = px.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            bytemuck::cast_slice(&h).to_vec()
        };
        match route_f32(ctx, width, height, kind) {
            Route::Cpu(format) if is_bc(format) => {
                let blocks = cached_chain(src_bytes, width, height, format, kind, stamp, || {
                    mip_chain_f32(width, height, rgba, kind)
                        .iter()
                        .map(|(w, h, px)| {
                            encode_blocks(*w, *h, |bx, by| bc6h_mode11_block(&gather_rgbf(px, *w, *h, bx, by)))
                        })
                        .collect()
                });
                Self::upload_levels(ctx, width, height, format, &blocks)
            }
            Route::GpuMips(format) => Self::upload_gpu_mips(ctx, width, height, format, &to_half(rgba), mips),
            Route::Cpu(format) | Route::Single(format) => {
                let levels = cached_chain(src_bytes, width, height, format, kind, stamp, || {
                    mip_chain_f32(width, height, rgba, kind).iter().map(|l| to_half(&l.2)).collect()
                });
                Self::upload_levels(ctx, width, height, format, &levels)
            }
        }
    }

    /// Fast path (tex_cache stamp key): a texture straight from a finished chain the disk cache holds, the same
    /// image the normal path would build from the pixels. Err unless [`cached_chain_fits`] (this device would route
    /// the picture through the cache to exactly `key`'s format and kind) and the chain has the right shape.
    pub fn from_cached_chain(
        ctx: &VkContext,
        key: &crate::tex_cache::TexKey,
        flags: i32,
        levels: &[Vec<u8>],
    ) -> Result<Self, String> {
        if !cached_chain_fits(ctx, key, flags, levels) {
            return Err(format!(
                "cached chain {}x{} format {} does not fit this device",
                key.width, key.height, key.format
            ));
        }
        Self::upload_levels(ctx, key.width, key.height, vk::Format::from_raw(key.format), levels)
    }

    /// Uploads ready-made levels (level 0 first, each tightly packed: texels or 4x4 blocks) into one image.
    pub(crate) fn upload_levels(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: vk::Format,
        levels: &[Vec<u8>],
    ) -> Result<Self, String> {
        let mip_levels = levels.len().max(1) as u32;
        let image = GpuImage::new_2d_mips(
            ctx,
            width,
            height,
            format,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            mip_levels,
            false,
        )?;
        let total: usize = levels.iter().map(|l| l.len()).sum();
        let staging = match GpuBuffer::new(
            ctx,
            total.max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        ) {
            Ok(b) => b,
            Err(e) => {
                image.destroy(ctx);
                return Err(e);
            }
        };
        let mut regions = Vec::with_capacity(levels.len());
        let mut offset = 0usize;
        for (level, bytes) in levels.iter().enumerate() {
            // buffer offsets of block-compressed copies must be multiples of the 16-byte block (every level is)
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped.add(offset), bytes.len());
            }
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(offset as vk::DeviceSize)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: mip_extent(image.width, level as u32),
                        height: mip_extent(image.height, level as u32),
                        depth: 1,
                    }),
            );
            offset += bytes.len();
        }
        let staging_buffer = staging.buffer;
        let res = submit_texture_upload(ctx, staging, |cmd| unsafe {
            GpuImage::transition_mips(
                ctx,
                cmd,
                image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                0,
                mip_levels,
            );
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging_buffer,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            GpuImage::transition_mips(
                ctx,
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                0,
                mip_levels,
            );
        });
        if let Err(e) = res {
            image.destroy(ctx);
            return Err(e);
        }
        Ok(Self { image })
    }

    /// Uploads level 0 and builds the rest on the GPU: each level a linear-filtered blit of the one above (Vulkan
    /// blits decode sRGB formats to linear before filtering and re-encode after, so sRGB mips don't darken).
    fn upload_gpu_mips(
        ctx: &VkContext,
        width: u32,
        height: u32,
        format: vk::Format,
        level0: &[u8],
        mips: u32,
    ) -> Result<Self, String> {
        let image = GpuImage::new_2d_mips(
            ctx,
            width,
            height,
            format,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            mips,
            false,
        )?;
        let mips = image.mip_levels;
        let staging = match GpuBuffer::new(
            ctx,
            level0.len().max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        ) {
            Ok(b) => b,
            Err(e) => {
                image.destroy(ctx);
                return Err(e);
            }
        };
        staging.write_mapped(level0);
        let staging_buffer = staging.buffer;
        let res = submit_texture_upload(ctx, staging, |cmd| unsafe {
            GpuImage::transition_mips(
                ctx,
                cmd,
                image.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                0,
                mips,
            );
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: image.width, height: image.height, depth: 1 })];
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging_buffer,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &region,
            );
            for level in 1..mips {
                let src = level - 1;
                GpuImage::transition_mips(
                    ctx,
                    cmd,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src,
                    1,
                );
                let corner = |l: u32| vk::Offset3D {
                    x: mip_extent(image.width, l) as i32,
                    y: mip_extent(image.height, l) as i32,
                    z: 1,
                };
                let layers = |l: u32| vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: l,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let blit = [vk::ImageBlit::default()
                    .src_subresource(layers(src))
                    .src_offsets([vk::Offset3D::default(), corner(src)])
                    .dst_subresource(layers(level))
                    .dst_offsets([vk::Offset3D::default(), corner(level)])];
                ctx.device.cmd_blit_image(
                    cmd,
                    image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &blit,
                    vk::Filter::LINEAR,
                );
                GpuImage::transition_mips(
                    ctx,
                    cmd,
                    image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    src,
                    1,
                );
            }
            GpuImage::transition_mips(
                ctx,
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mips - 1,
                1,
            );
        });
        if let Err(e) = res {
            image.destroy(ctx);
            return Err(e);
        }
        Ok(Self { image })
    }

    pub fn destroy(self, ctx: &VkContext) {
        // its upload may still be in flight (submit_texture_upload doesn't wait)
        ctx.reclaim_uploads(true);
        self.image.destroy(ctx);
    }
}

/// `ROSTRUM_RT_SYNC_TEX_UPLOAD=1`: every texture upload waits for its copy (the old behaviour, for A/B checks). By
/// default the copies are queued without a wait (VkContext::submit_upload_deferred), so a scene with many pictures
/// doesn't stall the CPU (mips, BC encode of the next picture) on each copy.
fn sync_texture_uploads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ROSTRUM_RT_SYNC_TEX_UPLOAD").map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true")))
}

/// Records and submits a texture upload reading `staging`, which this call owns: freed once the copy is done
/// (deferred) or right after it (synchronous). Queue order puts the copy before every later frame.
fn submit_texture_upload<F: FnOnce(vk::CommandBuffer)>(ctx: &VkContext, staging: GpuBuffer, f: F) -> Result<(), String> {
    if sync_texture_uploads() {
        let res = ctx.submit_one_shot(f);
        staging.destroy(ctx);
        return res;
    }
    // finish any async frame first, as submit_one_shot does, so the copy never races a frame in flight on the image
    if let Err(e) = ctx.wait_async() {
        staging.destroy(ctx);
        return Err(e);
    }
    let (buffer, memory, mapped, bytes) = (staging.buffer, staging.memory, !staging.mapped.is_null(), staging.size);
    match ctx.submit_upload_deferred(buffer, memory, mapped, bytes, f) {
        Ok(()) => {
            std::mem::forget(staging);
            Ok(())
        }
        Err(e) => {
            staging.destroy(ctx);
            Err(e)
        }
    }
}

/// The bindless texture table's free slots (renderer.rs `textures`). Materials and lights hold bindless indices, so a
/// released texture keeps its slot (a 1 x 1 stand-in is bound there) and the next texture added takes the lowest free
/// slot before the table grows: repeated texture edits (the same picture overwritten, a new picture each run) reuse
/// slots instead of piling GPU memory up to the card's limit. Every XPU device sees the same release / add calls in
/// the same order (lib.rs each_device), so indices stay equal across devices.
#[derive(Clone, Debug, Default)]
pub struct TexSlots {
    free: std::collections::BTreeSet<u32>,
}

impl TexSlots {
    /// The lowest free slot, taken; None = the caller appends a new slot.
    pub fn take(&mut self) -> Option<u32> {
        let first = self.free.iter().next().copied()?;
        self.free.remove(&first);
        Some(first)
    }

    /// Marks `idx` free. False (nothing changes) when `idx` is not a slot of a `table_len` table or is already free.
    pub fn release(&mut self, idx: u32, table_len: usize) -> bool {
        (idx as usize) < table_len && self.free.insert(idx)
    }

    pub fn is_free(&self, idx: u32) -> bool {
        self.free.contains(&idx)
    }

    /// Free slots.
    pub fn len(&self) -> usize {
        self.free.len()
    }

    pub fn is_empty(&self) -> bool {
        self.free.is_empty()
    }

    /// Slots holding a texture in a `table_len` table.
    pub fn live(&self, table_len: usize) -> usize {
        table_len.saturating_sub(self.free.len())
    }

    /// The table was emptied (rt_clear_textures): no slot is free.
    pub fn clear(&mut self) {
        self.free.clear();
    }
}

/// The texture ids a release frees: the ones `owned` that no user still references (`live`), each once, in order.
/// The host (hydra renderPass.cpp) keeps the same rule; this copy is for Rust callers and tests.
pub fn unreferenced_textures(owned: &[u32], live: &[u32]) -> Vec<u32> {
    let live: std::collections::HashSet<u32> = live.iter().copied().collect();
    let mut seen = std::collections::HashSet::new();
    owned
        .iter()
        .copied()
        .filter(|t| *t != crate::types::TEX_NONE && !live.contains(t) && seen.insert(*t))
        .collect()
}

/// BC applies: compression on, the device enabled `textureCompressionBC` (vk_ctx `supports_bc`), both sides large.
/// Pictures with fewer texels than this skip the disk cache (their mips + blocks cost less than hashing + a file).
pub const CACHE_MIN_TEXELS: u64 = 256 * 256;

/// Tightly packed bytes of one `w` x `h` level in `format` (4x4 blocks for BC): None for formats the CPU path never
/// writes.
pub fn level_bytes(format: vk::Format, w: u32, h: u32) -> Option<usize> {
    let (w, h) = (w as usize, h as usize);
    match format {
        vk::Format::BC7_SRGB_BLOCK | vk::Format::BC7_UNORM_BLOCK | vk::Format::BC6H_UFLOAT_BLOCK => {
            Some(w.div_ceil(4) * h.div_ceil(4) * 16)
        }
        vk::Format::R8G8B8A8_SRGB | vk::Format::R8G8B8A8_UNORM => Some(w * h * 4),
        vk::Format::R16G16B16A16_SFLOAT => Some(w * h * 8),
        _ => None,
    }
}

/// Whether `levels` is exactly the full chain [`mip_chain_rgba8`] / [`mip_chain_f32`] build for a `width` x `height`
/// picture in `format`: each level half the one above (at least 1), down to 1 x 1, each of the right byte size.
pub fn chain_shape_ok(levels: &[Vec<u8>], width: u32, height: u32, format: vk::Format) -> bool {
    let (mut w, mut h) = (width, height);
    for (i, l) in levels.iter().enumerate() {
        if level_bytes(format, w, h) != Some(l.len()) {
            return false;
        }
        if w == 1 && h == 1 {
            return i + 1 == levels.len();
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    false
}

fn kind_bits(kind: TexKind) -> u32 {
    (kind.srgb as u32) | ((kind.normal_map as u32) << 1)
}

/// How an upload builds its levels on a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// Mips (and BC blocks) built on the CPU through [`cached_chain`] (the disk cache when the picture is big enough).
    Cpu(vk::Format),
    /// One level as given (1 x 1 RGBA8; never cached).
    Single(vk::Format),
    /// Level 0 uploaded, the rest blitted on the GPU (never cached).
    GpuMips(vk::Format),
}

fn is_bc(format: vk::Format) -> bool {
    matches!(format, vk::Format::BC7_SRGB_BLOCK | vk::Format::BC7_UNORM_BLOCK | vk::Format::BC6H_UFLOAT_BLOCK)
}

/// The route of an 8-bit picture ([`GpuTexture::from_rgba8_kind`] follows it).
fn route_rgba8(ctx: &VkContext, width: u32, height: u32, kind: TexKind) -> Route {
    if use_bc(ctx, width, height) {
        return Route::Cpu(if kind.srgb { vk::Format::BC7_SRGB_BLOCK } else { vk::Format::BC7_UNORM_BLOCK });
    }
    let format = if kind.srgb { vk::Format::R8G8B8A8_SRGB } else { vk::Format::R8G8B8A8_UNORM };
    if full_mip_count(width, height) == 1 {
        return Route::Single(format);
    }
    if kind.normal_map || !can_blit_mips(ctx, format) {
        return Route::Cpu(format);
    }
    Route::GpuMips(format)
}

/// The route of a float picture ([`GpuTexture::from_rgba32f_kind`] follows it).
fn route_f32(ctx: &VkContext, width: u32, height: u32, kind: TexKind) -> Route {
    if use_bc(ctx, width, height) && !kind.normal_map {
        return Route::Cpu(vk::Format::BC6H_UFLOAT_BLOCK);
    }
    let format = vk::Format::R16G16B16A16_SFLOAT;
    if full_mip_count(width, height) > 1 && !kind.normal_map && can_blit_mips(ctx, format) {
        return Route::GpuMips(format);
    }
    Route::Cpu(format)
}

/// BC compression applies to large pictures on this device: what a stamp key records (tex_cache::TexStamp::key).
pub fn bc_allowed(ctx: &VkContext) -> bool {
    compression_enabled() && ctx.supports_bc
}

/// Whether a cached chain under `key`, looked up by a stamp with upload `flags` (as rt_add_texture_rgba8 /
/// rt_add_texture_rgbaf take them), is exactly what this device's normal upload of that picture would build: the
/// format says which source it came from (BC7 / RGBA8 = 8-bit, BC6H / RGBA16F = float), the kind matches that
/// source's flag handling (float ignores sRGB), the picture is big enough for the cache, the route picks the cache
/// with that very format, and the levels have the full chain's shape.
pub fn cached_chain_fits(ctx: &VkContext, key: &crate::tex_cache::TexKey, flags: i32, levels: &[Vec<u8>]) -> bool {
    cached_key_fits(ctx, key, flags) && chain_shape_ok(levels, key.width, key.height, vk::Format::from_raw(key.format))
}

/// [`cached_chain_fits`] without the levels' shape: source, kind, size and route only.
pub fn cached_key_fits(ctx: &VkContext, key: &crate::tex_cache::TexKey, flags: i32) -> bool {
    let (w, h) = (key.width, key.height);
    if w == 0 || h == 0 || (w as u64) * (h as u64) < CACHE_MIN_TEXELS {
        return false;
    }
    let format = vk::Format::from_raw(key.format);
    let route = match format {
        vk::Format::BC7_SRGB_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UNORM => {
            let kind = TexKind::from_flags(flags);
            if kind_bits(kind) != key.kind {
                return false;
            }
            route_rgba8(ctx, w, h, kind)
        }
        vk::Format::BC6H_UFLOAT_BLOCK | vk::Format::R16G16B16A16_SFLOAT => {
            let kind = TexKind::from_flags(flags & !1);
            if kind_bits(kind) != key.kind {
                return false;
            }
            route_f32(ctx, w, h, kind)
        }
        _ => return false,
    };
    route == Route::Cpu(format)
}

/// The finished mip chain of a picture: the chain another XPU device of this upload already built (tex_cache.rs
/// FanoutScope, so N devices filter / encode / read it once), else from the disk cache when this exact picture, kind
/// and output format was built before, else `build()` (mip filter + block encode), stored in the background for next
/// time.
fn cached_chain(
    src: &[u8],
    width: u32,
    height: u32,
    format: vk::Format,
    kind: TexKind,
    stamp: Option<u128>,
    build: impl FnOnce() -> Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    let fan_key = crate::tex_cache::FanoutKey {
        src_addr: src.as_ptr() as usize,
        src_len: src.len(),
        width,
        height,
        format: format.as_raw(),
        kind: kind_bits(kind),
    };
    if let Some(levels) = crate::tex_cache::fanout_get(&fan_key) {
        return levels;
    }
    let levels = disk_cached_chain(src, width, height, format, kind, stamp, build);
    crate::tex_cache::fanout_put(fan_key, &levels);
    levels
}

fn disk_cached_chain(
    src: &[u8],
    width: u32,
    height: u32,
    format: vk::Format,
    kind: TexKind,
    stamp: Option<u128>,
    build: impl FnOnce() -> Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    let cache = crate::tex_cache::TexCache::global();
    if !cache.enabled() || (width as u64) * (height as u64) < CACHE_MIN_TEXELS {
        return build();
    }
    let key = crate::tex_cache::TexKey::new(src, width, height, format.as_raw(), kind_bits(kind));
    if let Some(hit) = cache.load(&key) {
        if chain_shape_ok(&hit.levels, width, height, format) {
            // a content hit for a file the stamp didn't know (touched, renamed, new alias): record its alias
            cache.store_with_alias_in_background(key, None, stamp);
            return hit.levels;
        }
    }
    let levels = build();
    if chain_shape_ok(&levels, width, height, format) {
        let coverage = if !kind.normal_map {
            let texels = (width as usize).saturating_mul(height as usize);
            if src.len() == texels * 4 {
                crate::omm::Coverage::from_rgba8(width, height, src).map(|c| c.encode())
            } else if src.len() == texels * 16 {
                bytemuck::try_cast_slice::<u8, f32>(src)
                    .ok()
                    .and_then(|px| crate::omm::Coverage::from_rgbaf(width, height, px))
                    .map(|c| c.encode())
            } else {
                None
            }
        } else {
            None
        };
        let c = crate::tex_cache::CachedLevels { levels: levels.clone(), coverage };
        cache.store_with_alias_in_background(key, Some(c), stamp);
    }
    levels
}

fn use_bc(ctx: &VkContext, width: u32, height: u32) -> bool {
    compression_enabled() && ctx.supports_bc && width >= BC_MIN_SIDE && height >= BC_MIN_SIDE
}

/// The format can be the source and target of a linear-filtered blit (optimal tiling): GPU mips are possible.
fn can_blit_mips(ctx: &VkContext, format: vk::Format) -> bool {
    let props = unsafe { ctx.instance.get_physical_device_format_properties(ctx.physical_device, format) };
    props.optimal_tiling_features.contains(
        vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    )
}

/// The bindless textures' sampler: trilinear, REPEAT, and up to 8x anisotropic where the device supports
/// `samplerAnisotropy` (vk_ctx enables the feature whenever it is supported; the limit caps the level).
pub fn create_linear_sampler(ctx: &VkContext) -> Result<vk::Sampler, String> {
    let (aniso_ok, aniso_max) = unsafe {
        let feats = ctx.instance.get_physical_device_features(ctx.physical_device);
        let props = ctx.instance.get_physical_device_properties(ctx.physical_device);
        (feats.sampler_anisotropy == vk::TRUE, props.limits.max_sampler_anisotropy)
    };
    let ci = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        .anisotropy_enable(aniso_ok)
        .max_anisotropy(if aniso_ok { aniso_max.clamp(1.0, 8.0) } else { 1.0 })
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    unsafe { ctx.device.create_sampler(&ci, None) }
        .map_err(|e| format!("create_sampler: {e}"))
}

// --- Luna v3 M5-B §2: sparse virtual texture streaming (GPU side of `crate::sparse_tex`) ---
//
// Standard: id Tech 5/6 megatextures, UE5 Virtual Textures and Arnold/RenderMan .tx tile caches all keep a pinned
// coarse mip tail and stream fine tiles into a fixed pool by GPU feedback; on hardware with sparse residency the
// pool is bound straight into `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` images (DX12 tiled resources, Vulkan sparse).
// We do the same: [`SparseTexturePool`] owns the [`SparseTextureManager`] (policy, pure Rust) and executes its
// decisions on the device. A GPU without sparse residency streams nothing: its textures stay whole.
//
// Spaces and units:
// * pool memory: one `VkDeviceMemory` of `manager.budget_bytes()`; page `p` = bytes `p * PAGE_BYTES ..+ PAGE_BYTES`;
// * a streamed level's tile `(tx, ty)` covers texels `[tx * tile_w, min((tx + 1) * tile_w, level_w))` x same in y,
//   origin top-left of mip level `l`, bound to page `pages[ty * tiles_x + tx]`;
// * the mip tail is bound opaquely: tail page `i` covers image bytes `mip_tail_offset + i * PAGE_BYTES ..`.
//
// Applying a frame: [`SparseTexturePool::update`] = manager update + [`SparseTexturePool::apply_sparse_ops`]
// (evictions unbound, then binds bound, one `vkQueueBindSparse` waited on a fence); then the caller uploads each
// `FrameUpdate::binds` level with [`SparseTexturePool::upload_level`] (Vulkan: memory must be bound before a copy
// writes it, so bind comes first, upload second).

/// The logical device enables `sparseBinding` + `sparseResidencyImage2D` at `vkCreateDevice` whenever the GPU and
/// its queue family support them (vk_ctx.rs, `VkContext::supports_sparse_residency`). Sparse images on a device
/// without them are invalid usage, so [`SparseFeatures::enabled`] also requires that per-context flag.
pub const DEVICE_ENABLES_SPARSE_FEATURES: bool = true;

/// `ROSTRUM_RT_SPARSE=0|false|off|no`: no texture streaming even on sparse-capable devices (A/B checks).
pub fn sparse_residency_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ROSTRUM_RT_SPARSE") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

/// `ROSTRUM_RT_SPARSE_TILES=0|false|off|no`: streamed textures stream whole levels (the pre-rank-4 policy) instead
/// of tile by tile (A/B checks, and the fallback if a driver mishandles single-tile binds).
pub fn sparse_tiles_allowed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ROSTRUM_RT_SPARSE_TILES") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    })
}

/// What the device offers for sparse residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseFeatures {
    /// `VkPhysicalDeviceFeatures::sparseBinding`.
    pub sparse_binding: bool,
    /// `VkPhysicalDeviceFeatures::sparseResidencyImage2D`.
    pub sparse_residency_image2d: bool,
    /// The context's queue family has `VK_QUEUE_SPARSE_BINDING_BIT` (`vkQueueBindSparse` runs on `ctx.queue`).
    pub queue_sparse_binding: bool,
}

impl SparseFeatures {
    /// Vulkan sparse streaming only when all three hold; anything missing = no streaming (textures stay whole).
    pub fn vulkan_sparse(self) -> bool {
        self.queue_sparse_binding && self.sparse_binding && self.sparse_residency_image2d
    }

    /// What the physical device and queue family support (not necessarily enabled on the logical device).
    pub fn supported(ctx: &VkContext) -> Self {
        let (feats, families) = unsafe {
            (
                ctx.instance.get_physical_device_features(ctx.physical_device),
                ctx.instance.get_physical_device_queue_family_properties(ctx.physical_device),
            )
        };
        Self {
            sparse_binding: feats.sparse_binding == vk::TRUE,
            sparse_residency_image2d: feats.sparse_residency_image2_d == vk::TRUE,
            queue_sparse_binding: families
                .get(ctx.queue_family as usize)
                .is_some_and(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)),
        }
    }

    /// What this process may use: [`Self::supported`] when the device enabled the features
    /// ([`DEVICE_ENABLES_SPARSE_FEATURES`] and `ctx.supports_sparse_residency`) and `ROSTRUM_RT_SPARSE` allows it;
    /// else none (no streaming).
    pub fn enabled(ctx: &VkContext) -> Self {
        if DEVICE_ENABLES_SPARSE_FEATURES && ctx.supports_sparse_residency && sparse_residency_allowed() {
            Self::supported(ctx)
        } else {
            Self::default()
        }
    }
}

/// The Vulkan format a streamed [`TexFormat`] is stored in (`srgb` picks the sRGB variant where one exists).
pub fn vk_format_of(format: TexFormat, srgb: bool) -> vk::Format {
    match (format, srgb) {
        (TexFormat::Bc1, true) => vk::Format::BC1_RGBA_SRGB_BLOCK,
        (TexFormat::Bc1, false) => vk::Format::BC1_RGBA_UNORM_BLOCK,
        (TexFormat::Bc4, _) => vk::Format::BC4_UNORM_BLOCK,
        (TexFormat::Bc5, _) => vk::Format::BC5_UNORM_BLOCK,
        (TexFormat::Bc6h, _) => vk::Format::BC6H_UFLOAT_BLOCK,
        (TexFormat::Bc7, true) => vk::Format::BC7_SRGB_BLOCK,
        (TexFormat::Bc7, false) => vk::Format::BC7_UNORM_BLOCK,
        (TexFormat::R8, _) => vk::Format::R8_UNORM,
        (TexFormat::Rg8, _) => vk::Format::R8G8_UNORM,
        (TexFormat::R16f, _) => vk::Format::R16_SFLOAT,
        (TexFormat::Rgba8, true) => vk::Format::R8G8B8A8_SRGB,
        (TexFormat::Rgba8, false) => vk::Format::R8G8B8A8_UNORM,
        (TexFormat::R32f, _) => vk::Format::R32_SFLOAT,
        (TexFormat::Rgba16f, _) => vk::Format::R16G16B16A16_SFLOAT,
        (TexFormat::Rgba32f, _) => vk::Format::R32G32B32A32_SFLOAT,
    }
}

/// The streamed format + sRGB flag of a Vulkan format; `None` for formats the pool does not stream.
pub fn tex_format_of(format: vk::Format) -> Option<(TexFormat, bool)> {
    Some(match format {
        vk::Format::BC1_RGBA_SRGB_BLOCK => (TexFormat::Bc1, true),
        vk::Format::BC1_RGBA_UNORM_BLOCK => (TexFormat::Bc1, false),
        vk::Format::BC4_UNORM_BLOCK => (TexFormat::Bc4, false),
        vk::Format::BC5_UNORM_BLOCK => (TexFormat::Bc5, false),
        vk::Format::BC6H_UFLOAT_BLOCK => (TexFormat::Bc6h, false),
        vk::Format::BC7_SRGB_BLOCK => (TexFormat::Bc7, true),
        vk::Format::BC7_UNORM_BLOCK => (TexFormat::Bc7, false),
        vk::Format::R8_UNORM => (TexFormat::R8, false),
        vk::Format::R8G8_UNORM => (TexFormat::Rg8, false),
        vk::Format::R16_SFLOAT => (TexFormat::R16f, false),
        vk::Format::R8G8B8A8_SRGB => (TexFormat::Rgba8, true),
        vk::Format::R8G8B8A8_UNORM => (TexFormat::Rgba8, false),
        vk::Format::R32_SFLOAT => (TexFormat::R32f, false),
        vk::Format::R16G16B16A16_SFLOAT => (TexFormat::Rgba16f, false),
        vk::Format::R32G32B32A32_SFLOAT => (TexFormat::Rgba32f, false),
        _ => return None,
    })
}

/// One `VkSparseImageMemoryBind` as plain data: a tile rectangle of mip `level` (texels, origin top-left) and the
/// pool byte offset it maps to; `memory_offset: None` = unbind (`VK_NULL_HANDLE` memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseTileBind {
    pub level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub memory_offset: Option<u64>,
}

/// One `VkSparseMemoryBind` of the opaque mip tail as plain data: image bytes `resource_offset ..+ size` mapped to
/// pool bytes `memory_offset ..`; `None` = unbind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseOpaqueBind {
    pub resource_offset: u64,
    pub size: u64,
    pub memory_offset: Option<u64>,
}

/// The tile binds of streamed level `level` (row-major: tile `(tx, ty)` = `pages[ty * tiles_x + tx]`). Edge tiles
/// are clipped to the level (Vulkan allows a non-granular extent only where it reaches the subresource edge).
pub fn level_tile_binds(
    layout: &TextureLayout,
    level: u8,
    pages: &[u32],
    bind: bool,
) -> Result<Vec<SparseTileBind>, String> {
    if level >= layout.first_tail {
        return Err(format!("level_tile_binds: level {level} is in the mip tail (first tail {})", layout.first_tail));
    }
    let (tiles_x, tiles_y) = layout.tiles(level);
    if pages.len() != (tiles_x * tiles_y) as usize {
        return Err(format!("level_tile_binds: level {level} has {tiles_x}x{tiles_y} tiles, got {} pages", pages.len()));
    }
    let (lw, lh) = layout.level_extent(level);
    let mut out = Vec::with_capacity(pages.len());
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let (x, y) = (tx * layout.tile_w, ty * layout.tile_h);
            let page = pages[(ty * tiles_x + tx) as usize];
            out.push(SparseTileBind {
                level: level as u32,
                x,
                y,
                width: layout.tile_w.min(lw - x),
                height: layout.tile_h.min(lh - y),
                memory_offset: bind.then_some(page as u64 * PAGE_BYTES),
            });
        }
    }
    Ok(out)
}

/// The opaque binds of a mip tail of `tail_size` bytes at image offset `tail_offset` (both from
/// `vkGetImageSparseMemoryRequirements`) onto `pages`: one bind per page, the last one partial. Pages beyond the
/// tail size stay allocated but unbound. Err when the pages are too few.
pub fn mip_tail_binds(
    tail_offset: u64,
    tail_size: u64,
    pages: &[u32],
    bind: bool,
) -> Result<Vec<SparseOpaqueBind>, String> {
    let have = pages.len() as u64 * PAGE_BYTES;
    if tail_size > have {
        return Err(format!("mip tail is {tail_size} bytes, only {} pages ({have} bytes) pinned", pages.len()));
    }
    Ok(pages
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as u64 * PAGE_BYTES, p))
        .take_while(|&(at, _)| at < tail_size)
        .map(|(at, p)| SparseOpaqueBind {
            resource_offset: tail_offset + at,
            size: PAGE_BYTES.min(tail_size - at),
            memory_offset: bind.then_some(p as u64 * PAGE_BYTES),
        })
        .collect())
}

/// One frame's tile binds per texture, evictions (unbinds) first, then binds, in the order the manager returned
/// them. Textures no longer live are skipped (their images are gone, so nothing is left to unbind).
pub fn plan_sparse_frame(
    manager: &SparseTextureManager,
    evictions: &[LevelEvict],
    binds: &[LevelBind],
) -> Result<(Vec<(TextureId, Vec<SparseTileBind>)>, Vec<(TextureId, Vec<SparseTileBind>)>), String> {
    let mut unbind = Vec::with_capacity(evictions.len());
    for e in evictions {
        if let Ok(layout) = manager.layout(e.texture) {
            unbind.push((e.texture, level_tile_binds(layout, e.level, &e.pages, false)?));
        }
    }
    let mut bind = Vec::with_capacity(binds.len());
    for b in binds {
        if let Ok(layout) = manager.layout(b.texture) {
            bind.push((b.texture, level_tile_binds(layout, b.level, &b.pages, true)?));
        }
    }
    Ok((unbind, bind))
}

/// The tile binds of single tiles (LUNA-NEXT rank 4: per-tile residency): each `(texture, level, tile, page)` as its
/// texel rectangle (`sparse_tex::tile_rect`) bound to its page, or unbound. Textures no longer live are skipped.
pub fn single_tile_binds(
    manager: &SparseTextureManager,
    tiles: &[(TextureId, u8, u32, u32)],
    bind: bool,
) -> Vec<(TextureId, SparseTileBind)> {
    tiles
        .iter()
        .filter_map(|&(id, level, tile, page)| {
            let layout = manager.layout(id).ok()?;
            let (x, y, width, height) = tile_rect(layout, level, tile);
            Some((id, SparseTileBind { level: level as u32, x, y, width, height, memory_offset: bind.then_some(page as u64 * PAGE_BYTES) }))
        })
        .collect()
}

fn to_vk_tile_bind(b: &SparseTileBind, memory: vk::DeviceMemory) -> vk::SparseImageMemoryBind {
    vk::SparseImageMemoryBind {
        subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: b.level, array_layer: 0 },
        offset: vk::Offset3D { x: b.x as i32, y: b.y as i32, z: 0 },
        extent: vk::Extent3D { width: b.width, height: b.height, depth: 1 },
        memory: if b.memory_offset.is_some() { memory } else { vk::DeviceMemory::null() },
        memory_offset: b.memory_offset.unwrap_or(0),
        flags: vk::SparseMemoryBindFlags::empty(),
    }
}

fn to_vk_opaque_bind(b: &SparseOpaqueBind, memory: vk::DeviceMemory) -> vk::SparseMemoryBind {
    vk::SparseMemoryBind {
        resource_offset: b.resource_offset,
        size: b.size,
        memory: if b.memory_offset.is_some() { memory } else { vk::DeviceMemory::null() },
        memory_offset: b.memory_offset.unwrap_or(0),
        flags: vk::SparseMemoryBindFlags::empty(),
    }
}

/// A texture streamed through a Vulkan sparse-residency image.
pub struct SparseImage {
    pub image: vk::Image,
    /// View over every mip level (shaders clamp their LOD to the residency table's finest resident level).
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    /// Byte offset of the mip tail in the image's opaque address space.
    pub mip_tail_offset: u64,
    /// Bytes of the mip tail.
    pub mip_tail_size: u64,
}

/// GPU side of the sparse virtual texture pool: the [`SparseTextureManager`] plus a pool `VkDeviceMemory` bound into
/// Vulkan sparse-residency images.
pub struct SparseTexturePool {
    pub manager: SparseTextureManager,
    pub features: SparseFeatures,
    memory: vk::DeviceMemory,
    memory_type_bits: u32,
    images: HashMap<u32, SparseImage>,
}

impl SparseTexturePool {
    /// A pool of `pool_bytes` (whole pages). Its memory is allocated with the first image (its memory type comes
    /// from that image). Err when `features` offer no Vulkan sparse residency or the pool holds no page.
    pub fn new(pool_bytes: u64, features: SparseFeatures) -> Result<Self, String> {
        if !features.vulkan_sparse() {
            return Err("sparse texture pool: the device has no Vulkan sparse residency".into());
        }
        let manager = SparseTextureManager::new(SparseTexConfig::new(pool_bytes));
        if manager.total_pages() == 0 {
            return Err(format!("sparse texture pool of {pool_bytes} bytes holds no {PAGE_BYTES}-byte page"));
        }
        Ok(Self { manager, features, memory: vk::DeviceMemory::null(), memory_type_bits: 0, images: HashMap::new() })
    }

    /// The sparse image of a live texture.
    pub fn image(&self, id: TextureId) -> Option<&SparseImage> {
        self.manager.is_live(id).then(|| self.images.get(&id.slot)).flatten()
    }

    /// Adds a texture: pins its mip tail (unbinding whatever the manager evicted for room), creates its sparse
    /// image and binds the tail. Upload the tail levels next with [`Self::upload_level`]. On error the manager is
    /// left as before.
    pub fn register(&mut self, ctx: &VkContext, desc: TextureDesc, srgb: bool) -> Result<Registration, String> {
        let reg = self.manager.register(desc).map_err(|e| e.to_string())?;
        self.apply_sparse_ops(ctx, &reg.evictions, &[])?;
        if let Err(e) = self.create_sparse_image(ctx, reg.id, &reg.tail_pages, srgb) {
            let _ = self.manager.unregister(reg.id);
            return Err(e);
        }
        Ok(reg)
    }

    /// [`Self::register`] for a texture made resident tile by tile (`SparseTextureManager::register_tiled`).
    pub fn register_tiled(&mut self, ctx: &VkContext, desc: TextureDesc, srgb: bool) -> Result<Registration, String> {
        let reg = self.manager.register_tiled(desc).map_err(|e| e.to_string())?;
        self.apply_sparse_ops(ctx, &reg.evictions, &[])?;
        self.apply_tile_ops(ctx, &reg.tile_evictions, &[])?;
        if let Err(e) = self.create_sparse_image(ctx, reg.id, &reg.tail_pages, srgb) {
            let _ = self.manager.unregister(reg.id);
            return Err(e);
        }
        Ok(reg)
    }

    /// One frame of whole-level and tiled textures (`SparseTextureManager::update_tiled`): every unbind (levels,
    /// then tiles) before every bind. Upload each returned level with [`Self::upload_level`] and the tiles with
    /// [`Self::upload_tiles`].
    pub fn update_tiled(&mut self, ctx: &VkContext, whole: &[u32], cells: &[(TextureId, Vec<u32>)]) -> Result<FrameUpdate, String> {
        let upd = self.manager.update_tiled(whole, cells);
        self.apply_sparse_ops(ctx, &upd.evictions, &[])?;
        self.apply_tile_ops(ctx, &upd.tile_evictions, &[])?;
        self.apply_sparse_ops(ctx, &[], &upd.binds)?;
        self.apply_tile_ops(ctx, &[], &upd.tile_binds)?;
        Ok(upd)
    }

    /// Single tiles unbound (evicted), then bound: one `vkQueueBindSparse` batch each, waited on a fence.
    pub fn apply_tile_ops(&mut self, ctx: &VkContext, evicts: &[TileEvict], binds: &[TileBind]) -> Result<(), String> {
        let memory = self.memory;
        let gone: Vec<(TextureId, u8, u32, u32)> = evicts.iter().map(|e| (e.texture, e.level, e.tile, e.page)).collect();
        let made: Vec<(TextureId, u8, u32, u32)> = binds.iter().map(|b| (b.texture, b.level, b.tile, b.page)).collect();
        let group = |tiles: Vec<(TextureId, SparseTileBind)>| -> Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)> {
            let mut by: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)> = vec![];
            for (id, t) in tiles {
                // (an evicted tile of a texture since unregistered: its image is gone with its binds)
                let Some(img) = self.images.get(&id.slot) else { continue };
                match by.iter_mut().find(|(i, _)| *i == img.image) {
                    Some((_, v)) => v.push(to_vk_tile_bind(&t, memory)),
                    None => by.push((img.image, vec![to_vk_tile_bind(&t, memory)])),
                }
            }
            by
        };
        let unbind = group(single_tile_binds(&self.manager, &gone, false));
        let bind = group(single_tile_binds(&self.manager, &made, true));
        let unbind_infos: Vec<vk::SparseImageMemoryBindInfo> =
            unbind.iter().map(|(img, b)| vk::SparseImageMemoryBindInfo::default().image(*img).binds(b)).collect();
        let bind_infos: Vec<vk::SparseImageMemoryBindInfo> =
            bind.iter().map(|(img, b)| vk::SparseImageMemoryBindInfo::default().image(*img).binds(b)).collect();
        let mut batches = Vec::with_capacity(2);
        if !unbind_infos.is_empty() {
            batches.push(vk::BindSparseInfo::default().image_binds(&unbind_infos));
        }
        if !bind_infos.is_empty() {
            batches.push(vk::BindSparseInfo::default().image_binds(&bind_infos));
        }
        if batches.is_empty() {
            return Ok(());
        }
        self.submit_bind_sparse(ctx, &batches)
    }

    /// Uploads resident tiles, all in one staging buffer and one submit: each `(texture, level, tile, the whole
    /// level's bytes)` packs its tile out of the level (`sparse_tex::pack_rect`) and copies it in place; the rest of
    /// the level is kept (SHADER_READ_ONLY -> TRANSFER_DST -> SHADER_READ_ONLY on that level). Err when a tile is not
    /// resident or a level is short.
    pub fn upload_tiles(&self, ctx: &VkContext, tiles: &[(TextureId, u8, u32, &[u8])]) -> Result<(), String> {
        let ids: Vec<(TextureId, u8, u32)> = tiles.iter().map(|&(id, level, tile, _)| (id, level, tile)).collect();
        self.upload_tiles_with(ctx, &ids, |i, format, lw, lh, rect| pack_rect(format, lw, lh, tiles[i].3, rect))
    }

    /// [`Self::upload_tiles`] with each tile's packed bytes from `pack(index into tiles, format, level width,
    /// level height, texel rect)` (None = its level is short or unreadable): a streamed texture whose levels wait in
    /// a `level_store::LevelStore` reads only the block rows each tile spans.
    pub fn upload_tiles_with(
        &self,
        ctx: &VkContext,
        tiles: &[(TextureId, u8, u32)],
        mut pack: impl FnMut(usize, TexFormat, u32, u32, (u32, u32, u32, u32)) -> Option<Vec<u8>>,
    ) -> Result<(), String> {
        if tiles.is_empty() {
            return Ok(());
        }
        let mut data: Vec<u8> = vec![];
        // per (image, level): its regions
        let mut groups: Vec<(vk::Image, u32, Vec<vk::BufferImageCopy>)> = vec![];
        for (i, &(id, level, tile)) in tiles.iter().enumerate() {
            let layout = self.manager.layout(id).map_err(|e| e.to_string())?;
            if !self.manager.is_tile_resident(id, level, tile).map_err(|e| e.to_string())? {
                return Err(format!("upload_tiles: tile {tile} of level {level} of slot {} is not resident", id.slot));
            }
            let img = self.images.get(&id.slot).ok_or("upload_tiles: texture has no sparse image")?;
            let (lw, lh) = layout.level_extent(level);
            let rect = tile_rect(layout, level, tile);
            let packed = pack(i, layout.desc.format, lw, lh, rect)
                .ok_or_else(|| format!("upload_tiles: level {level} ({lw}x{lh}) of slot {} is short", id.slot))?;
            // offsets stay a multiple of the largest block (16 bytes)
            data.resize(data.len().next_multiple_of(16), 0);
            let region = vk::BufferImageCopy::default()
                .buffer_offset(data.len() as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level as u32,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: rect.0 as i32, y: rect.1 as i32, z: 0 })
                .image_extent(vk::Extent3D { width: rect.2, height: rect.3, depth: 1 });
            data.extend_from_slice(&packed);
            match groups.iter_mut().find(|(i, l, _)| *i == img.image && *l == level as u32) {
                Some((_, _, r)) => r.push(region),
                None => groups.push((img.image, level as u32, vec![region])),
            }
        }
        let staging = GpuBuffer::new(
            ctx,
            data.len().max(16) as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        staging.write_mapped(&data);
        let res = ctx.submit_one_shot(|cmd| unsafe {
            for (image, level, regions) in &groups {
                let ro = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                let dst = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                GpuImage::transition_mips(ctx, cmd, *image, ro, dst, *level, 1);
                ctx.device.cmd_copy_buffer_to_image(cmd, staging.buffer, *image, dst, regions);
                GpuImage::transition_mips(ctx, cmd, *image, dst, ro, *level, 1);
            }
        });
        staging.destroy(ctx);
        res
    }

    /// Removes a texture: waits for the queue, destroys its sparse image (which drops its binds), frees its pages.
    pub fn unregister(&mut self, ctx: &VkContext, id: TextureId) -> Result<(), String> {
        self.manager.unregister(id).map_err(|e| e.to_string())?;
        if let Some(img) = self.images.remove(&id.slot) {
            unsafe {
                let _ = ctx.wait_in_flight();
                ctx.device.destroy_image_view(img.view, None);
                ctx.device.destroy_image(img.image, None);
            }
        }
        Ok(())
    }

    /// One frame: feeds the raw GPU feedback buffer (`buf[slot]` = finest requested mip or `FEEDBACK_NONE`) to the
    /// manager and applies its binds / evictions. Upload every returned `binds` level with [`Self::upload_level`].
    pub fn update(&mut self, ctx: &VkContext, feedback: &[u32]) -> Result<FrameUpdate, String> {
        let upd = self.manager.update_from_gpu_buffer(feedback);
        self.apply_sparse_ops(ctx, &upd.evictions, &upd.binds)?;
        Ok(upd)
    }

    /// Creates the `SPARSE_BINDING | SPARSE_RESIDENCY` image of a registered texture, checks the driver's sparse
    /// layout matches the manager's (granularity = tile, same first tail level, tail fits its pages), allocates the
    /// pool memory on first use, binds the tail and moves every level to SHADER_READ_ONLY_OPTIMAL.
    pub fn create_sparse_image(
        &mut self,
        ctx: &VkContext,
        id: TextureId,
        tail_pages: &[u32],
        srgb: bool,
    ) -> Result<(), String> {
        let layout = self.manager.layout(id).map_err(|e| e.to_string())?.clone();
        let format = vk_format_of(layout.desc.format, srgb);
        let mip_levels = layout.mip_levels as u32;
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: layout.desc.width, height: layout.desc.height, depth: 1 })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { ctx.device.create_image(&ci, None) }.map_err(|e| format!("create sparse image: {e}"))?;
        let fail = |msg: String| -> Result<(), String> {
            unsafe { ctx.device.destroy_image(image, None) };
            Err(msg)
        };
        let (req, sparse) = unsafe {
            (ctx.device.get_image_memory_requirements(image), ctx.device.get_image_sparse_memory_requirements(image))
        };
        let Some(sreq) = sparse.iter().find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR))
        else {
            return fail(format!("{format:?}: no colour sparse memory requirements"));
        };
        let g = sreq.format_properties.image_granularity;
        if (g.width, g.height) != (layout.tile_w, layout.tile_h) {
            return fail(format!(
                "{format:?}: sparse granularity {}x{} != manager tile {}x{}",
                g.width, g.height, layout.tile_w, layout.tile_h
            ));
        }
        if sreq.image_mip_tail_first_lod.min(mip_levels) != layout.first_tail as u32 {
            return fail(format!(
                "{format:?}: driver mip tail starts at level {}, manager at {}",
                sreq.image_mip_tail_first_lod, layout.first_tail
            ));
        }
        if req.alignment == 0 || PAGE_BYTES % req.alignment != 0 {
            return fail(format!("sparse alignment {} does not divide the {PAGE_BYTES}-byte page", req.alignment));
        }
        let tail_size = if layout.first_tail < layout.mip_levels { sreq.image_mip_tail_size } else { 0 };
        let tail = match mip_tail_binds(sreq.image_mip_tail_offset, tail_size, tail_pages, true) {
            Ok(t) => t,
            Err(e) => return fail(e),
        };
        if self.memory == vk::DeviceMemory::null() {
            let mem_type = match ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                Ok(t) => t,
                Err(e) => return fail(e),
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(self.manager.budget_bytes())
                .memory_type_index(mem_type);
            match unsafe { ctx.device.allocate_memory(&ai, None) } {
                Ok(m) => {
                    self.memory = m;
                    self.memory_type_bits = 1 << mem_type;
                }
                Err(e) => return fail(format!("allocate sparse pool ({} bytes): {e}", self.manager.budget_bytes())),
            }
        } else if req.memory_type_bits & self.memory_type_bits == 0 {
            return fail(format!("{format:?}: sparse image cannot use the pool's memory type"));
        }
        let opaque: Vec<vk::SparseMemoryBind> = tail.iter().map(|b| to_vk_opaque_bind(b, self.memory)).collect();
        if !opaque.is_empty() {
            let infos = [vk::SparseImageOpaqueMemoryBindInfo::default().image(image).binds(&opaque)];
            if let Err(e) = self.submit_bind_sparse(ctx, &[vk::BindSparseInfo::default().image_opaque_binds(&infos)]) {
                return fail(e);
            }
        }
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = match unsafe { ctx.device.create_image_view(&view_ci, None) } {
            Ok(v) => v,
            Err(e) => return fail(format!("create sparse image view: {e}")),
        };
        let res = ctx.submit_one_shot(|cmd| {
            GpuImage::transition_mips(
                ctx,
                cmd,
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                0,
                mip_levels,
            );
        });
        if let Err(e) = res {
            unsafe { ctx.device.destroy_image_view(view, None) };
            return fail(e);
        }
        self.images.insert(
            id.slot,
            SparseImage {
                image,
                view,
                format,
                width: layout.desc.width,
                height: layout.desc.height,
                mip_levels,
                mip_tail_offset: sreq.image_mip_tail_offset,
                mip_tail_size: tail_size,
            },
        );
        Ok(())
    }

    /// Executes a frame's residency changes: one `vkQueueBindSparse` with two batches, unbinds (evictions) first,
    /// then binds, waited on a fence.
    pub fn apply_sparse_ops(
        &mut self,
        ctx: &VkContext,
        evictions: &[LevelEvict],
        binds: &[LevelBind],
    ) -> Result<(), String> {
        if evictions.is_empty() && binds.is_empty() {
            return Ok(());
        }
        let (unbind, bind) = plan_sparse_frame(&self.manager, evictions, binds)?;
        let memory = self.memory;
        let to_vk = |plan: &[(TextureId, Vec<SparseTileBind>)]| -> Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)> {
            plan.iter()
                .filter_map(|(id, tiles)| {
                    let img = self.images.get(&id.slot)?;
                    Some((img.image, tiles.iter().map(|t| to_vk_tile_bind(t, memory)).collect()))
                })
                .collect()
        };
        let unbind_vk = to_vk(&unbind);
        let bind_vk = to_vk(&bind);
        let unbind_infos: Vec<vk::SparseImageMemoryBindInfo> = unbind_vk
            .iter()
            .map(|(img, b)| vk::SparseImageMemoryBindInfo::default().image(*img).binds(b))
            .collect();
        let bind_infos: Vec<vk::SparseImageMemoryBindInfo> = bind_vk
            .iter()
            .map(|(img, b)| vk::SparseImageMemoryBindInfo::default().image(*img).binds(b))
            .collect();
        let mut batches = Vec::with_capacity(2);
        if !unbind_infos.is_empty() {
            batches.push(vk::BindSparseInfo::default().image_binds(&unbind_infos));
        }
        if !bind_infos.is_empty() {
            batches.push(vk::BindSparseInfo::default().image_binds(&bind_infos));
        }
        if batches.is_empty() {
            return Ok(());
        }
        self.submit_bind_sparse(ctx, &batches)
    }

    fn submit_bind_sparse(&self, ctx: &VkContext, batches: &[vk::BindSparseInfo]) -> Result<(), String> {
        unsafe {
            let fence = ctx
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create bind-sparse fence: {e}"))?;
            if let Err(e) = ctx.check_alive() {
                ctx.device.destroy_fence(fence, None);
                return Err(e);
            }
            if let Err(e) = ctx.device.queue_bind_sparse(ctx.queue, batches, fence) {
                ctx.device.destroy_fence(fence, None);
                if e == vk::Result::ERROR_DEVICE_LOST {
                    ctx.mark_lost("GPU device lost (VK_ERROR_DEVICE_LOST) at vkQueueBindSparse");
                    return Err(crate::vk_ctx::GPU_LOST_ERROR.to_string());
                }
                return Err(format!("vkQueueBindSparse: {e}"));
            }
            let res = ctx.wait_fences(&[fence]).map_err(|e| format!("bind-sparse fence: {e}"));
            // a fence still pending on a queue that stopped answering is never destroyed
            if res.is_ok() || !ctx.is_lost() {
                ctx.device.destroy_fence(fence, None);
            }
            res
        }
    }

    /// Uploads one resident level of a texture: `bytes` = the whole level tightly packed (texels, or 4x4 blocks for
    /// BC; `format.level_bytes(w, h)` bytes): one copy into the bound level. Err when the level is not resident.
    pub fn upload_level(&self, ctx: &VkContext, id: TextureId, level: u8, bytes: &[u8]) -> Result<(), String> {
        let layout = self.manager.layout(id).map_err(|e| e.to_string())?;
        if !self.manager.is_resident(id, level).map_err(|e| e.to_string())? {
            return Err(format!("upload_level: level {level} of slot {} is not resident", id.slot));
        }
        let fmt = layout.desc.format;
        let (lw, lh) = layout.level_extent(level);
        let need = fmt.level_bytes(lw, lh) as usize;
        if bytes.len() < need {
            return Err(format!("upload_level: level {level} ({lw}x{lh}) needs {need} bytes, got {}", bytes.len()));
        }
        let bytes = &bytes[..need];
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let img = self.images.get(&id.slot).ok_or("upload_level: texture has no sparse image")?;
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { mip_level: level as u32, ..layers })
            .image_extent(vk::Extent3D { width: lw, height: lh, depth: 1 });
        copy_to_image(ctx, img.image, bytes, &[region], level as u32, vk::ImageLayout::UNDEFINED)
    }

    /// Frees every image and the pool memory (waits for the queue first).
    pub fn destroy(mut self, ctx: &VkContext) {
        unsafe {
            let _ = ctx.wait_idle();
            for (_, img) in self.images.drain() {
                ctx.device.destroy_image_view(img.view, None);
                ctx.device.destroy_image(img.image, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                ctx.device.free_memory(self.memory, None);
            }
        }
    }
}

/// Stages `data` and copies `regions` into mip `level` of `image`: `old_layout` -> TRANSFER_DST -> SHADER_READ_ONLY
/// (UNDEFINED discards only that level, which the copy overwrites whole).
fn copy_to_image(
    ctx: &VkContext,
    image: vk::Image,
    data: &[u8],
    regions: &[vk::BufferImageCopy],
    level: u32,
    old_layout: vk::ImageLayout,
) -> Result<(), String> {
    let staging = GpuBuffer::new(
        ctx,
        data.len().max(16) as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        false,
    )?;
    staging.write_mapped(data);
    let res = ctx.submit_one_shot(|cmd| unsafe {
        GpuImage::transition_mips(ctx, cmd, image, old_layout, vk::ImageLayout::TRANSFER_DST_OPTIMAL, level, 1);
        ctx.device.cmd_copy_buffer_to_image(cmd, staging.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, regions);
        GpuImage::transition_mips(
            ctx,
            cmd,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            level,
            1,
        );
    });
    staging.destroy(ctx);
    res
}

// --- CPU mip chains (for BC levels and normal maps): 2x2 box filter, edge texels repeated on odd sides ---

fn srgb_to_linear(s: f32) -> f32 {
    if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = srgb_to_linear(i as f32 / 255.0);
        }
        t
    })
}

/// Luna M5 Slice B: a texture as the sparse pool streams it. `levels[l]` is level `l` tightly packed in `format`
/// (texels or 4x4 blocks) for [`SparseTexturePool::upload_level`], the very chain the ordinary upload of the same
/// picture builds (and the disk cache keeps). The raster viewport's preview is one small level of it
/// ([`StreamedTexture::preview`]), so no second 8-bit chain is held.
pub struct StreamedTexture {
    pub format: TexFormat,
    pub srgb: bool,
    pub width: u32,
    pub height: u32,
    pub levels: Vec<Vec<u8>>,
}

/// What a streamed texture is made from: the host's decoded pixels (8-bit or float, as rt_add_texture_rgba8 /
/// rt_add_texture_rgbaf take them) or a finished chain the disk cache held (rt_add_texture_cached).
pub enum StreamSource<'a> {
    Rgba8(&'a [u8]),
    Rgbaf(&'a [f32]),
    Chain { format: vk::Format, levels: Vec<Vec<u8>> },
}

/// The level of a `width` x `height` chain of `count` levels whose larger side is at most `most` (the raster
/// viewport's preview of a streamed texture), else the last one.
pub fn preview_level(width: u32, height: u32, count: usize, most: u32) -> usize {
    (0..count).find(|&l| (width >> l).max(1).max((height >> l).max(1)) <= most).unwrap_or(count.saturating_sub(1))
}

/// The streamed format of a picture: BC7 / BC6H when this device compresses it (as the ordinary upload does), else
/// RGBA8 / RGBA16F. `float`: a float picture (BC6H has no normal-map form: those stay RGBA16F, as route_f32).
pub fn stream_format(bc: bool, float: bool, normal_map: bool) -> TexFormat {
    match (float, bc) {
        (false, true) => TexFormat::Bc7,
        (false, false) => TexFormat::Rgba8,
        (true, true) if !normal_map => TexFormat::Bc6h,
        (true, _) => TexFormat::Rgba16f,
    }
}

impl StreamedTexture {
    /// The raster viewport's ordinary copy: the chain from its first level of at most `most` px a side down.
    pub fn preview(&self, ctx: &VkContext, most: u32) -> Result<GpuTexture, String> {
        let l = preview_level(self.width, self.height, self.levels.len(), most);
        let (w, h) = ((self.width >> l).max(1), (self.height >> l).max(1));
        GpuTexture::upload_levels(ctx, w, h, vk_format_of(self.format, self.srgb), &self.levels[l..])
    }
}

/// Builds a [`StreamedTexture`]: the full mip chain down to 1x1, filtered and encoded exactly as the ordinary upload
/// ([`GpuTexture::from_rgba8_kind_stamped`] / [`GpuTexture::from_rgba32f_kind_stamped`]), through the disk cache
/// (with the file's `stamp` alias) wherever that upload goes through it, so both share one cached chain.
pub fn streamed_texture(
    ctx: &VkContext,
    width: u32,
    height: u32,
    src: StreamSource,
    kind: TexKind,
    stamp: Option<u128>,
) -> Result<StreamedTexture, String> {
    let make = |format: TexFormat, srgb: bool, levels: Vec<Vec<u8>>| {
        if chain_shape_ok(&levels, width, height, vk_format_of(format, srgb)) {
            Ok(StreamedTexture { format, srgb, width, height, levels })
        } else {
            Err(format!("streamed texture {width}x{height}: its chain has the wrong shape"))
        }
    };
    match src {
        StreamSource::Rgba8(rgba) => {
            let need = (width as usize) * (height as usize) * 4;
            if width == 0 || height == 0 || rgba.len() < need {
                return Err(format!("rgba8 texture {width}x{height}: {} bytes, need {need}", rgba.len()));
            }
            let rgba = &rgba[..need];
            let format = stream_format(use_bc(ctx, width, height), false, kind.normal_map);
            let vkf = vk_format_of(format, kind.srgb);
            let build = || -> Vec<Vec<u8>> {
                let chain = mip_chain_rgba8(width, height, rgba, kind);
                if format == TexFormat::Bc7 {
                    chain
                        .iter()
                        .map(|(w, h, px)| encode_blocks(*w, *h, |bx, by| bc7_mode6_block(&gather_rgba8(px, *w, *h, bx, by))))
                        .collect()
                } else {
                    chain.into_iter().map(|l| l.2).collect()
                }
            };
            // the disk cache only where the ordinary upload uses it (its key then is the same chain's)
            let levels = if route_rgba8(ctx, width, height, kind) == Route::Cpu(vkf) {
                cached_chain(rgba, width, height, vkf, kind, stamp, build)
            } else {
                build()
            };
            make(format, kind.srgb, levels)
        }
        StreamSource::Rgbaf(rgba) => {
            let need = (width as usize) * (height as usize) * 4;
            if width == 0 || height == 0 || rgba.len() < need {
                return Err(format!("float texture {width}x{height}: {} floats, need {need}", rgba.len()));
            }
            let rgba = &rgba[..need];
            let format = stream_format(use_bc(ctx, width, height), true, kind.normal_map);
            let vkf = vk_format_of(format, false);
            let build = || -> Vec<Vec<u8>> {
                let chain = mip_chain_f32(width, height, rgba, kind);
                if format == TexFormat::Bc6h {
                    chain
                        .iter()
                        .map(|(w, h, px)| encode_blocks(*w, *h, |bx, by| bc6h_mode11_block(&gather_rgbf(px, *w, *h, bx, by))))
                        .collect()
                } else {
                    chain
                        .iter()
                        .map(|l| {
                            let h: Vec<u16> = l.2.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                            bytemuck::cast_slice(&h).to_vec()
                        })
                        .collect()
                }
            };
            let levels = if route_f32(ctx, width, height, kind) == Route::Cpu(vkf) {
                cached_chain(bytemuck::cast_slice(rgba), width, height, vkf, kind, stamp, build)
            } else {
                build()
            };
            make(format, false, levels)
        }
        StreamSource::Chain { format, levels } => {
            let (tf, srgb) = tex_format_of(format).ok_or_else(|| format!("cached chain format {} is not streamed", format.as_raw()))?;
            make(tf, srgb, levels)
        }
    }
}

/// Every level of an RGBA8 texture, level 0 first: (width, height, texels). sRGB colour is averaged in linear
/// light (so mips never darken), alpha and data linearly, normal maps as unit vectors (renormalised).
pub fn mip_chain_rgba8(width: u32, height: u32, rgba: &[u8], kind: TexKind) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, rgba.to_vec())];
    while let Some((w, h, src)) = levels.last().filter(|l| l.0 > 1 || l.1 > 1) {
        let next = half_rgba8(*w, *h, src, kind);
        levels.push(next);
    }
    levels
}

/// The level below an RGBA8 one, as [`mip_chain_rgba8`] averages it.
fn half_rgba8(w: u32, h: u32, src: &[u8], kind: TexKind) -> (u32, u32, Vec<u8>) {
    let lut = srgb_lut();
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut dst = vec![0u8; nw as usize * nh as usize * 4];
    par_rows(&mut dst, (nw * 4) as usize, |y, row| {
        for x in 0..nw {
            let xs = [(2 * x).min(w - 1), (2 * x + 1).min(w - 1)];
            let ys = [(2 * y).min(h - 1), (2 * y + 1).min(h - 1)];
            let mut acc = [0.0f32; 4];
            for &sy in &ys {
                for &sx in &xs {
                    let i = (sy as usize * w as usize + sx as usize) * 4;
                    for c in 0..4 {
                        let b = src[i + c];
                        acc[c] += if kind.srgb && c < 3 {
                            lut[b as usize]
                        } else if kind.normal_map && c < 3 {
                            b as f32 / 127.5 - 1.0
                        } else {
                            b as f32 / 255.0
                        };
                    }
                }
            }
            for a in acc.iter_mut() {
                *a *= 0.25;
            }
            if kind.normal_map {
                let l = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
                let (nx, ny, nz) = if l > 1e-6 { (acc[0] / l, acc[1] / l, acc[2] / l) } else { (0.0, 0.0, 1.0) };
                acc[0] = nx * 0.5 + 0.5;
                acc[1] = ny * 0.5 + 0.5;
                acc[2] = nz * 0.5 + 0.5;
            } else if kind.srgb {
                for a in acc.iter_mut().take(3) {
                    *a = linear_to_srgb(*a);
                }
            }
            let o = (x * 4) as usize;
            for c in 0..4 {
                row[o + c] = (acc[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    });
    (nw, nh, dst)
}

/// Every level of a linear float RGBA texture, level 0 first (normal maps renormalised).
pub fn mip_chain_f32(width: u32, height: u32, rgba: &[f32], kind: TexKind) -> Vec<(u32, u32, Vec<f32>)> {
    let mut levels = vec![(width, height, rgba.to_vec())];
    while let Some((w, h, src)) = levels.last().filter(|l| l.0 > 1 || l.1 > 1) {
        let next = half_f32(*w, *h, src, kind);
        levels.push(next);
    }
    levels
}

/// The level below a float one, as [`mip_chain_f32`] averages it.
pub fn half_f32(w: u32, h: u32, src: &[f32], kind: TexKind) -> (u32, u32, Vec<f32>) {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut dst = vec![0.0f32; nw as usize * nh as usize * 4];
    par_rows(&mut dst, (nw * 4) as usize, |y, row| {
        for x in 0..nw {
            let xs = [(2 * x).min(w - 1), (2 * x + 1).min(w - 1)];
            let ys = [(2 * y).min(h - 1), (2 * y + 1).min(h - 1)];
            let o = (x * 4) as usize;
            for &sy in &ys {
                for &sx in &xs {
                    let i = (sy as usize * w as usize + sx as usize) * 4;
                    for c in 0..4 {
                        let v = src[i + c];
                        row[o + c] += if v.is_finite() { v * 0.25 } else { 0.0 };
                    }
                }
            }
            if kind.normal_map {
                let n = [row[o] * 2.0 - 1.0, row[o + 1] * 2.0 - 1.0, row[o + 2] * 2.0 - 1.0];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                for c in 0..3 {
                    row[o + c] = n[c] / l * 0.5 + 0.5;
                }
            }
        }
    });
    (nw, nh, dst)
}

/// A picture is never halved for want of memory below this side: what a card can't hold at this size it can't hold.
const SMALLEST_FIT: u32 = 1024;

/// `picture` (width, height, pixels) as `make` builds it at the first size that fits: its own, else halved (`half`,
/// the mips' own filter, so it looks as its next level does) until no side passes `most_side` (the device's largest
/// texture) and the card's memory holds it. `make` hears whether the size is the one every load of the file ends at:
/// false once memory ran short, when the disk cache must not keep it for the file.
fn fitted<T, R>(
    most_side: u32,
    picture: (u32, u32, &[T]),
    half: impl Fn(u32, u32, &[T]) -> (u32, u32, Vec<T>),
    make: impl Fn(u32, u32, &[T], bool) -> Result<R, String>,
) -> Result<R, String> {
    let mut smaller: Option<(u32, u32, Vec<T>)> = None;
    let mut whole = true;
    loop {
        let (w, h, px) = smaller.as_ref().map_or(picture, |(w, h, px)| (*w, *h, px.as_slice()));
        if w.max(h) <= most_side.max(1) {
            match make(w, h, px, whole) {
                Err(e) if crate::mem::out_of_memory(&e) && w.max(h) > SMALLEST_FIT => {
                    eprintln!("[rostrum-rt] a picture of {w}x{h} doesn't fit in the card's free memory ({e}); shown at half its size");
                    whole = false;
                }
                made => return made,
            }
        }
        let next = half(w, h, px);
        smaller = Some(next);
    }
}

/// How often the sky's picture is halved before it goes up: it is one level of 16 bytes a pixel, so one a third of a
/// 4 GB card big would leave no room for the scene. Never over a sixth of the card's memory, nor its largest side.
pub fn dome_halvings(mut w: u32, mut h: u32, most_side: u32, card_bytes: u64) -> u32 {
    let mut n = 0;
    while w.max(h) > most_side.max(1) || (w.max(h) > SMALLEST_FIT && w as u64 * h as u64 * 16 > card_bytes / 6) {
        (w, h) = ((w / 2).max(1), (h / 2).max(1));
        n += 1;
    }
    n
}

#[cfg(test)]
mod stream_route_tests {
    use super::*;
    use crate::renderer::{streams_texture, SPARSE_PREVIEW_SIDE, SPARSE_STREAM_MIN_SIDE};

    #[test]
    fn every_big_texture_streams_and_small_ones_stay_whole() {
        // § 4 item 1: the FFI entries (8-bit, float, stamped, cached) all ask this one rule
        assert!(streams_texture(SPARSE_STREAM_MIN_SIDE, 16, 16384));
        assert!(streams_texture(8192, 8192, 16384));
        assert!(!streams_texture(SPARSE_STREAM_MIN_SIDE - 1, SPARSE_STREAM_MIN_SIDE - 1, 16384));
        // larger than the device takes: halved to fit by the ordinary upload, never streamed whole
        assert!(!streams_texture(32768, 512, 16384));
    }

    #[test]
    fn the_streamed_format_is_the_ordinary_uploads() {
        assert_eq!(stream_format(true, false, false), TexFormat::Bc7);
        assert_eq!(stream_format(true, false, true), TexFormat::Bc7);
        assert_eq!(stream_format(false, false, false), TexFormat::Rgba8);
        assert_eq!(stream_format(true, true, false), TexFormat::Bc6h);
        // BC6H has no normal-map form (route_f32): RGBA16F
        assert_eq!(stream_format(true, true, true), TexFormat::Rgba16f);
        assert_eq!(stream_format(false, true, false), TexFormat::Rgba16f);
    }

    #[test]
    fn the_preview_is_the_first_level_within_its_side() {
        // 8192 x 4096: levels 8192, 4096, 2048, 1024 -> level 3
        let n = full_mip_count(8192, 4096) as usize;
        assert_eq!(preview_level(8192, 4096, n, SPARSE_PREVIEW_SIDE), 3);
        assert_eq!(preview_level(1024, 1024, 11, SPARSE_PREVIEW_SIDE), 0);
        // a chain cut short ends at its last level
        assert_eq!(preview_level(8192, 8192, 2, SPARSE_PREVIEW_SIDE), 1);
    }

    #[test]
    fn a_cached_chain_streams_as_its_own_format() {
        // the disk cache's BC7 sRGB chain is streamed as it is (tex_format_of), never re-encoded
        assert_eq!(tex_format_of(vk::Format::BC7_SRGB_BLOCK), Some((TexFormat::Bc7, true)));
        assert_eq!(tex_format_of(vk::Format::R16G16B16A16_SFLOAT), Some((TexFormat::Rgba16f, false)));
    }
}

#[cfg(test)]
mod fit_tests {
    use super::*;

    const PLAIN: TexKind = TexKind { srgb: false, normal_map: false };

    #[test]
    fn a_picture_over_the_devices_largest_side_is_halved_until_it_fits() {
        let px = vec![200u8; 64 * 8 * 4];
        let made = fitted(16, (64, 8, &px[..]), |w, h, p| half_rgba8(w, h, p, PLAIN), |w, h, p, whole| Ok((w, h, p[0], p.len(), whole)));
        assert_eq!(made, Ok((16, 2, 200, 16 * 2 * 4, true)));
        let made = fitted(64, (64, 8, &px[..]), |_, _, _| unreachable!(), |w, h, _, _| Ok((w, h)));
        assert_eq!(made, Ok((64, 8)), "one that fits goes up as it is");
    }

    #[test]
    fn a_picture_the_card_has_no_room_for_is_halved_and_any_other_error_is_not() {
        let full = format!("allocate_memory: {}", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        let px = vec![0.5f32; 2048 * 2 * 4];
        let half = |w: u32, h: u32, p: &[f32]| half_f32(w, h, p, PLAIN);
        let made = fitted(4096, (2048, 2, &px[..]), half, |w, _, _, whole| if w > 1024 { Err(full.clone()) } else { Ok((w, whole)) });
        assert_eq!(made, Ok((1024, false)));
        let refused: Result<(), String> = fitted(4096, (2048, 2, &px[..]), half, |_, _, _, _| Err(full.clone()));
        assert_eq!(refused, Err(full.clone()), "not below the smallest size");
        let lost: Result<(), String> = fitted(4096, (2048, 2, &px[..]), half, |_, _, _, _| Err("lost".into()));
        assert_eq!(lost, Err("lost".to_string()));
    }

    #[test]
    fn the_sky_leaves_room_for_the_scene() {
        let gb = 1u64 << 30;
        assert_eq!(dome_halvings(8192, 4096, 32768, 4 * gb), 0);
        assert_eq!(dome_halvings(16384, 8192, 32768, 4 * gb), 1);
        assert_eq!(dome_halvings(16384, 8192, 32768, 16 * gb), 0);
        assert_eq!(dome_halvings(16384, 8192, 8192, 64 * gb), 1);
    }
}

/// Levels (or block rows) smaller than this many elements are filled on the calling thread: spawning costs more.
const PAR_MIN_ELEMS: usize = 1 << 16;

/// Fills `dst` row by row (`row_len` elements a row; `f(y, row)`), rows spread over up to 8 CPU threads
/// (tex_cache::worker_threads) when the level is big enough. Each row is written by exactly one call, so the result
/// is the same as the plain loop.
fn par_rows<T: Send, F: Fn(u32, &mut [T]) + Sync>(dst: &mut [T], row_len: usize, f: F) {
    if dst.len() < PAR_MIN_ELEMS {
        for (y, row) in dst.chunks_mut(row_len.max(1)).enumerate() {
            f(y as u32, row);
        }
        return;
    }
    par_rows_forced(dst, row_len, f);
}

/// [`par_rows`] without the size test: always spread over the worker threads (when there is more than one row).
fn par_rows_forced<T: Send, F: Fn(u32, &mut [T]) + Sync>(dst: &mut [T], row_len: usize, f: F) {
    let row_len = row_len.max(1);
    let rows = dst.len() / row_len;
    let threads = crate::tex_cache::worker_threads().min(rows.max(1));
    if threads <= 1 {
        for (y, row) in dst.chunks_mut(row_len).enumerate() {
            f(y as u32, row);
        }
        return;
    }
    let rows_per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in dst.chunks_mut(rows_per * row_len).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (r, row) in chunk.chunks_mut(row_len).enumerate() {
                    f((ci * rows_per + r) as u32, row);
                }
            });
        }
    });
}

// --- BC block encoders (CPU, up to 8 cores) ---

/// Encodes a w x h level as 4x4 blocks (row-major, partial edge blocks repeat the edge texels), 16 bytes a block,
/// rows of blocks spread over the CPU's cores.
fn encode_blocks<F>(w: u32, h: u32, block: F) -> Vec<u8>
where
    F: Fn(u32, u32) -> [u8; 16] + Sync,
{
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; (bw * bh * 16) as usize];
    // one block costs ~ a texel row of mip filtering x 16: thread any level with more than ~1k blocks
    let row_bytes = (bw * 16) as usize;
    let fill = |by: u32, row: &mut [u8]| {
        for bx in 0..bw {
            let b = block(bx, by);
            row[(bx * 16) as usize..(bx * 16 + 16) as usize].copy_from_slice(&b);
        }
    };
    if (bw * bh) < 1024 {
        for (by, row) in out.chunks_mut(row_bytes).enumerate() {
            fill(by as u32, row);
        }
    } else {
        par_rows_forced(&mut out, row_bytes, fill);
    }
    out
}

fn gather_rgba8(px: &[u8], w: u32, h: u32, bx: u32, by: u32) -> [[u8; 4]; 16] {
    let mut out = [[0u8; 4]; 16];
    for j in 0..4u32 {
        for i in 0..4u32 {
            let x = (bx * 4 + i).min(w - 1);
            let y = (by * 4 + j).min(h - 1);
            let o = ((y * w + x) * 4) as usize;
            out[(j * 4 + i) as usize].copy_from_slice(&px[o..o + 4]);
        }
    }
    out
}

fn gather_rgbf(px: &[f32], w: u32, h: u32, bx: u32, by: u32) -> [[f32; 3]; 16] {
    let mut out = [[0.0f32; 3]; 16];
    for j in 0..4u32 {
        for i in 0..4u32 {
            let x = (bx * 4 + i).min(w - 1);
            let y = (by * 4 + j).min(h - 1);
            let o = ((y * w + x) * 4) as usize;
            out[(j * 4 + i) as usize] = [px[o], px[o + 1], px[o + 2]];
        }
    }
    out
}

/// The 4-bit index weights (of 64) BC6H and BC7 share.
const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// LSB-first bit writer over a 128-bit block (the BC6H / BC7 bit order).
struct Bits128 {
    v: u128,
    n: u32,
}

impl Bits128 {
    fn new() -> Self {
        Self { v: 0, n: 0 }
    }
    fn put(&mut self, value: u32, bits: u32) {
        let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
        self.v |= ((value & mask) as u128) << self.n;
        self.n += bits;
    }
    fn bytes(&self) -> [u8; 16] {
        debug_assert_eq!(self.n, 128);
        self.v.to_le_bytes()
    }
}

/// The principal axis of `n`-channel points (power iteration on the covariance), normalised; zero for flat blocks.
fn principal_axis<const N: usize>(pts: &[[f32; N]; 16]) -> ([f32; N], [f32; N]) {
    let mut mean = [0.0f32; N];
    for p in pts {
        for c in 0..N {
            mean[c] += p[c] / 16.0;
        }
    }
    let mut cov = [[0.0f32; N]; N];
    for p in pts {
        for a in 0..N {
            for b in 0..N {
                cov[a][b] += (p[a] - mean[a]) * (p[b] - mean[b]);
            }
        }
    }
    // start along the widest channel range (robust for near-diagonal covariances)
    let mut axis = [0.0f32; N];
    for c in 0..N {
        let (lo, hi) = pts.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[c]), hi.max(p[c])));
        axis[c] = hi - lo;
    }
    for _ in 0..8 {
        let mut next = [0.0f32; N];
        for a in 0..N {
            for b in 0..N {
                next[a] += cov[a][b] * axis[b];
            }
        }
        let l = next.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(l > 1e-12) {
            break;
        }
        for c in 0..N {
            axis[c] = next[c] / l;
        }
    }
    let l = axis.iter().map(|v| v * v).sum::<f32>().sqrt();
    if l > 1e-12 {
        for v in axis.iter_mut() {
            *v /= l;
        }
    } else {
        axis = [0.0; N];
    }
    (mean, axis)
}

/// The points' extremes along their principal axis: the two endpoint candidates.
fn axis_endpoints<const N: usize>(pts: &[[f32; N]; 16]) -> ([f32; N], [f32; N]) {
    let (mean, axis) = principal_axis(pts);
    let (mut tmin, mut tmax) = (f32::MAX, f32::MIN);
    for p in pts {
        let t: f32 = (0..N).map(|c| (p[c] - mean[c]) * axis[c]).sum();
        tmin = tmin.min(t);
        tmax = tmax.max(t);
    }
    if tmin > tmax {
        return (mean, mean);
    }
    let mut e0 = [0.0f32; N];
    let mut e1 = [0.0f32; N];
    for c in 0..N {
        e0[c] = mean[c] + axis[c] * tmin;
        e1[c] = mean[c] + axis[c] * tmax;
    }
    (e0, e1)
}

/// BC7 mode 6: one subset, RGBA 7.7.7.7 endpoints + a p-bit each, 4-bit indices. Endpoints from the block's principal
/// axis (RGBA), every p-bit pair tried, then one least-squares refit of the endpoints to the chosen indices.
///
/// A block whose 16 alphas are all 255 (or all 0) keeps that alpha bit-exact: both alpha endpoints are locked to
/// 127 with both p-bits 1 (`(127 << 1) | 1 == 255`), or to 0 with both p-bits 0, so every index decodes to exactly
/// 255 (0). Without the lock the search may pick a p-bit of 0 for better RGB, decoding opaque alpha as 254 / 255:
/// the shader then reads opacity 0.996 and lets a fraction of rays through solid walls.
pub fn bc7_mode6_block(px: &[[u8; 4]; 16]) -> [u8; 16] {
    let pts: [[f32; 4]; 16] = std::array::from_fn(|i| px[i].map(|v| v as f32));
    let (e0, e1) = axis_endpoints(&pts);
    // (alpha endpoint q, p-bit) forced on both endpoints when the block's alpha is uniformly opaque / transparent
    let alpha_lock: Option<(u32, u32)> = if px.iter().all(|p| p[3] == 255) {
        Some((127, 1))
    } else if px.iter().all(|p| p[3] == 0) {
        Some((0, 0))
    } else {
        None
    };
    let p_bits: &[u32] = match alpha_lock {
        Some((_, 1)) => &[1],
        Some(_) => &[0],
        None => &[0, 1],
    };

    // quantise an 8-bit target to 7 bits + the given p-bit: value = (q << 1) | p
    let quant = |v: f32, p: u32| -> u32 { (((v - p as f32) / 2.0).round().clamp(0.0, 127.0)) as u32 };
    let eval = |q0: [u32; 4], q1: [u32; 4], p0: u32, p1: u32| -> (u64, [u32; 16]) {
        let a: [u32; 4] = q0.map(|q| (q << 1) | p0);
        let b: [u32; 4] = q1.map(|q| (q << 1) | p1);
        let pal: [[i32; 4]; 16] = std::array::from_fn(|k| {
            let w = WEIGHTS4[k];
            std::array::from_fn(|c| ((a[c] * (64 - w) + b[c] * w + 32) >> 6) as i32)
        });
        let mut idx = [0u32; 16];
        let mut err = 0u64;
        for (i, p) in px.iter().enumerate() {
            let mut best = (u64::MAX, 0u32);
            for (k, e) in pal.iter().enumerate() {
                let d: u64 = (0..4).map(|c| {
                    let d = e[c] - p[c] as i32;
                    (d * d) as u64
                }).sum();
                if d < best.0 {
                    best = (d, k as u32);
                }
            }
            idx[i] = best.1;
            err += best.0;
        }
        (err, idx)
    };

    let fit = |e0: [f32; 4], e1: [f32; 4]| -> (u64, [u32; 4], [u32; 4], u32, u32, [u32; 16]) {
        let mut best = (u64::MAX, [0u32; 4], [0u32; 4], 0u32, 0u32, [0u32; 16]);
        for &p0 in p_bits {
            for &p1 in p_bits {
                let mut q0 = e0.map(|v| quant(v, p0));
                let mut q1 = e1.map(|v| quant(v, p1));
                if let Some((qa, _)) = alpha_lock {
                    q0[3] = qa;
                    q1[3] = qa;
                }
                let (err, idx) = eval(q0, q1, p0, p1);
                if err < best.0 {
                    best = (err, q0, q1, p0, p1, idx);
                }
            }
        }
        best
    };

    let mut best = fit(e0, e1);
    // least-squares endpoints for the chosen weights: minimise sum |(1 - w) e0 + w e1 - p|^2 per channel
    if best.0 > 0 {
        let (mut aa, mut ab, mut bb) = (0.0f32, 0.0f32, 0.0f32);
        let mut ap = [0.0f32; 4];
        let mut bp = [0.0f32; 4];
        for i in 0..16 {
            let w = WEIGHTS4[best.5[i] as usize] as f32 / 64.0;
            let (a, b) = (1.0 - w, w);
            aa += a * a;
            ab += a * b;
            bb += b * b;
            for c in 0..4 {
                ap[c] += a * pts[i][c];
                bp[c] += b * pts[i][c];
            }
        }
        let det = aa * bb - ab * ab;
        if det.abs() > 1e-6 {
            let r0: [f32; 4] = std::array::from_fn(|c| ((bb * ap[c] - ab * bp[c]) / det).clamp(0.0, 255.0));
            let r1: [f32; 4] = std::array::from_fn(|c| ((aa * bp[c] - ab * ap[c]) / det).clamp(0.0, 255.0));
            let refit = fit(r0, r1);
            if refit.0 < best.0 {
                best = refit;
            }
        }
    }

    let (_, mut q0, mut q1, mut p0, mut p1, mut idx) = best;
    // the anchor (texel 0) index is stored with 3 bits: its top bit must be 0
    if idx[0] >= 8 {
        std::mem::swap(&mut q0, &mut q1);
        std::mem::swap(&mut p0, &mut p1);
        for i in idx.iter_mut() {
            *i = 15 - *i;
        }
    }
    let mut bits = Bits128::new();
    bits.put(1 << 6, 7); // mode 6
    for c in 0..4 {
        bits.put(q0[c], 7);
        bits.put(q1[c], 7);
    }
    bits.put(p0, 1);
    bits.put(p1, 1);
    bits.put(idx[0], 3);
    for &i in &idx[1..] {
        bits.put(i, 4);
    }
    bits.bytes()
}

/// A linear float -> its unsigned half bits, clamped to the largest finite half (0x7BFF); negatives / NaN = 0.
fn half_bits_unsigned(v: f32) -> i32 {
    if !(v > 0.0) {
        return 0;
    }
    (f16::from_f32(v).to_bits() as i32).min(0x7BFF)
}

/// BC6H unsigned unquantise (10-bit endpoints) then finish: the half bits endpoint `q` interpolates to with weight w.
fn bc6h_unq10(q: i32) -> i32 {
    if q == 0 {
        0
    } else if q == 1023 {
        0xFFFF
    } else {
        ((q << 16) + 0x8000) >> 10
    }
}

fn bc6h_value(q0: i32, q1: i32, w: u32) -> i32 {
    let a = bc6h_unq10(q0);
    let b = bc6h_unq10(q1);
    let v = (a * (64 - w as i32) + b * w as i32 + 32) >> 6;
    (v * 31) >> 6
}

/// BC6H mode 11 (unsigned): one region, 10-bit RGB endpoints with no delta, 4-bit indices. Fitting happens on the
/// texels' half bits (a log-like scale, as the format interpolates), endpoints along the principal axis.
pub fn bc6h_mode11_block(px: &[[f32; 3]; 16]) -> [u8; 16] {
    let hb: [[f32; 3]; 16] = std::array::from_fn(|i| px[i].map(|v| half_bits_unsigned(v) as f32));
    let (e0, e1) = axis_endpoints(&hb);
    // inverse of bc6h_value(q, *, 0) ~ q * 31 + 15
    let quant = |h: f32| -> i32 { (((h - 15.0) / 31.0).round().clamp(0.0, 1023.0)) as i32 };
    let mut q0 = e0.map(quant);
    let mut q1 = e1.map(quant);
    let pal: [[i32; 3]; 16] =
        std::array::from_fn(|k| std::array::from_fn(|c| bc6h_value(q0[c], q1[c], WEIGHTS4[k])));
    let mut idx = [0u32; 16];
    for (i, p) in hb.iter().enumerate() {
        let mut best = (i64::MAX, 0u32);
        for (k, e) in pal.iter().enumerate() {
            let d: i64 = (0..3).map(|c| {
                let d = (e[c] - p[c] as i32) as i64;
                d * d
            }).sum();
            if d < best.0 {
                best = (d, k as u32);
            }
        }
        idx[i] = best.1;
    }
    if idx[0] >= 8 {
        std::mem::swap(&mut q0, &mut q1);
        for i in idx.iter_mut() {
            *i = 15 - *i;
        }
    }
    let mut bits = Bits128::new();
    bits.put(0b00011, 5); // mode 11 (value 3 read LSB-first)
    for c in 0..3 {
        bits.put(q0[c] as u32, 10);
    }
    for c in 0..3 {
        bits.put(q1[c] as u32, 10);
    }
    bits.put(idx[0], 3);
    for &i in &idx[1..] {
        bits.put(i, 4);
    }
    bits.bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_slots_are_reused_lowest_first() {
        let mut slots = TexSlots::default();
        assert_eq!(slots.take(), None, "an empty free list appends");
        assert!(slots.release(5, 8));
        assert!(slots.release(2, 8));
        assert!(slots.release(7, 8));
        assert_eq!(slots.len(), 3);
        assert_eq!(slots.live(8), 5);
        assert_eq!(slots.take(), Some(2));
        assert_eq!(slots.take(), Some(5));
        assert!(!slots.is_free(5));
        assert!(slots.is_free(7));
        assert_eq!(slots.take(), Some(7));
        assert_eq!(slots.take(), None);
    }

    #[test]
    fn a_slot_is_released_once_and_only_inside_the_table() {
        let mut slots = TexSlots::default();
        assert!(slots.release(3, 4));
        assert!(!slots.release(3, 4), "a second release of the same slot changes nothing");
        assert!(!slots.release(4, 4), "past the table's end");
        assert!(!slots.release(u32::MAX, 4));
        assert_eq!(slots.len(), 1);
        slots.clear();
        assert!(slots.is_empty());
        assert_eq!(slots.take(), None);
    }

    /// The HYPER-ION leak: every edit of a textured material loaded its picture again (same path, new contents) into a
    /// new slot and never freed the old one. With release + reuse the table stays as big as the live set.
    #[test]
    fn repeated_texture_edits_keep_the_table_at_the_live_size() {
        let mut slots = TexSlots::default();
        let mut table_len = 0usize;
        let add = |slots: &mut TexSlots, table_len: &mut usize| -> u32 {
            slots.take().unwrap_or_else(|| {
                *table_len += 1;
                (*table_len - 1) as u32
            })
        };
        // a scene of 3 textured materials
        let mut live: Vec<u32> = (0..3).map(|_| add(&mut slots, &mut table_len)).collect();
        for _edit in 0..200 {
            // the first material's picture is overwritten: a new texture, the old one no longer referenced
            let fresh = add(&mut slots, &mut table_len);
            let owned: Vec<u32> = live.iter().copied().chain([fresh]).collect();
            live[0] = fresh;
            for t in unreferenced_textures(&owned, &live) {
                assert!(slots.release(t, table_len));
            }
            assert_eq!(slots.live(table_len), 3);
        }
        assert!(table_len <= 4, "the table grew to {table_len} slots for 3 live textures");
    }

    #[test]
    fn unreferenced_textures_skip_live_none_and_repeats() {
        let none = crate::types::TEX_NONE;
        assert_eq!(unreferenced_textures(&[4, 1, 9, 4, none, 2], &[1, 2]), vec![4, 9]);
        assert!(unreferenced_textures(&[], &[1]).is_empty());
        assert!(unreferenced_textures(&[3], &[3]).is_empty());
    }

    fn read_bits(v: u128, at: &mut u32, n: u32) -> u32 {
        let r = ((v >> *at) & ((1u128 << n) - 1)) as u32;
        *at += n;
        r
    }

    /// Reference BC7 mode-6 decoder (Khronos Data Format spec) for the round-trip tests.
    fn decode_bc7_mode6(b: [u8; 16]) -> [[u8; 4]; 16] {
        let v = u128::from_le_bytes(b);
        let mut at = 0;
        assert_eq!(read_bits(v, &mut at, 7), 1 << 6);
        let mut e = [[0u32; 4]; 2];
        for c in 0..4 {
            e[0][c] = read_bits(v, &mut at, 7);
            e[1][c] = read_bits(v, &mut at, 7);
        }
        let p0 = read_bits(v, &mut at, 1);
        let p1 = read_bits(v, &mut at, 1);
        for c in 0..4 {
            e[0][c] = (e[0][c] << 1) | p0;
            e[1][c] = (e[1][c] << 1) | p1;
        }
        std::array::from_fn(|i| {
            let k = read_bits(v, &mut at, if i == 0 { 3 } else { 4 });
            let w = WEIGHTS4[k as usize];
            std::array::from_fn(|c| ((e[0][c] * (64 - w) + e[1][c] * w + 32) >> 6) as u8)
        })
    }

    fn decode_bc6h_mode11(b: [u8; 16]) -> [[f32; 3]; 16] {
        let v = u128::from_le_bytes(b);
        let mut at = 0;
        assert_eq!(read_bits(v, &mut at, 5), 3);
        let mut e = [[0i32; 3]; 2];
        for s in 0..2 {
            for c in 0..3 {
                e[s][c] = read_bits(v, &mut at, 10) as i32;
            }
        }
        std::array::from_fn(|i| {
            let k = read_bits(v, &mut at, if i == 0 { 3 } else { 4 });
            std::array::from_fn(|c| f16::from_bits(bc6h_value(e[0][c], e[1][c], WEIGHTS4[k as usize]) as u16).to_f32())
        })
    }

    #[test]
    fn bc7_gradient_round_trips_within_a_few_steps() {
        let px: [[u8; 4]; 16] = std::array::from_fn(|i| {
            let t = (i * 17) as u8;
            [t, 255 - t, t / 2 + 40, 255]
        });
        let back = decode_bc7_mode6(bc7_mode6_block(&px));
        for i in 0..16 {
            for c in 0..4 {
                let d = (back[i][c] as i32 - px[i][c] as i32).abs();
                assert!(d <= 6, "texel {i} channel {c}: {} vs {}", back[i][c], px[i][c]);
            }
        }
    }

    /// Opaque blocks of many RGB shapes (flat even / odd values, gradients, noise, two-colour) must decode with
    /// every alpha exactly 255: an opacity of 254/255 lets rays through solid walls (Atelier Lumiere plaster leak).
    #[test]
    fn bc7_mode6_opaque_block_decodes_exact_255_alpha() {
        let mut blocks: Vec<[[u8; 4]; 16]> = vec![
            [[200, 120, 64, 255]; 16], // even RGB: an unlocked search picks p = 0 (exact RGB, alpha 254)
            [[0, 0, 0, 255]; 16],
            [[254, 254, 254, 255]; 16],
            [[2, 100, 252, 255]; 16],
            [[201, 121, 65, 255]; 16],
            std::array::from_fn(|i| [(i * 16) as u8, (i * 8) as u8, (i * 4) as u8, 255]),
            std::array::from_fn(|i| if i % 3 == 0 { [10, 220, 30, 255] } else { [240, 12, 180, 255] }),
        ];
        let mut s = 0x1234_5678u32;
        for _ in 0..64 {
            blocks.push(std::array::from_fn(|_| {
                let mut c = [255u8; 4];
                for v in c.iter_mut().take(3) {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = (s >> 24) as u8 & 0xFE; // even values, the case that used to pick p = 0
                }
                c
            }));
        }
        for (b, px) in blocks.iter().enumerate() {
            let enc = bc7_mode6_block(px);
            let back = decode_bc7_mode6(enc);
            for (i, t) in back.iter().enumerate() {
                assert_eq!(t[3], 255, "block {b} texel {i}: alpha {} (rgb {:?})", t[3], &t[..3]);
            }
            // the alpha endpoints and p-bits themselves: q = 127, p0 = p1 = 1
            let v = u128::from_le_bytes(enc);
            let mut at = 7 + 6 * 7;
            assert_eq!(read_bits(v, &mut at, 7), 127, "block {b}: alpha endpoint 0");
            assert_eq!(read_bits(v, &mut at, 7), 127, "block {b}: alpha endpoint 1");
            assert_eq!(read_bits(v, &mut at, 1), 1, "block {b}: p0");
            assert_eq!(read_bits(v, &mut at, 1), 1, "block {b}: p1");
            // the RGB stays close (the lock costs at most a step of the forced p-bit)
            if b < 5 {
                for t in back {
                    for c in 0..3 {
                        assert!((t[c] as i32 - px[0][c] as i32).abs() <= 1, "block {b}: {:?} vs {:?}", t, px[0]);
                    }
                }
            }
        }
    }

    #[test]
    fn bc7_mode6_transparent_block_decodes_exact_0_alpha() {
        let blocks: [[[u8; 4]; 16]; 3] = [
            [[201, 121, 65, 0]; 16],
            [[255, 255, 255, 0]; 16],
            std::array::from_fn(|i| [(i * 16) as u8, 255 - (i * 8) as u8, 77, 0]),
        ];
        for (b, px) in blocks.iter().enumerate() {
            for (i, t) in decode_bc7_mode6(bc7_mode6_block(px)).iter().enumerate() {
                assert_eq!(t[3], 0, "block {b} texel {i}: alpha {}", t[3]);
            }
        }
    }

    #[test]
    fn mip_chain_keeps_opaque_alpha_exact() {
        let (w, h) = (8u32, 6u32);
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| [(i * 37) as u8, (i * 11) as u8, (i * 5) as u8, 255]).collect();
        for kind in [
            TexKind { srgb: true, normal_map: false },
            TexKind { srgb: false, normal_map: false },
            TexKind { srgb: false, normal_map: true },
        ] {
            for (lw, lh, px) in mip_chain_rgba8(w, h, &rgba, kind) {
                assert!(px.chunks(4).all(|t| t[3] == 255), "level {lw}x{lh}: opaque alpha lost");
            }
        }
    }

    #[test]
    fn bc7_flat_block_is_exact_enough() {
        let px = [[200u8, 13, 77, 128]; 16];
        let back = decode_bc7_mode6(bc7_mode6_block(&px));
        for t in back {
            for c in 0..4 {
                assert!((t[c] as i32 - px[0][c] as i32).abs() <= 1);
            }
        }
    }

    #[test]
    fn bc6h_hdr_block_keeps_relative_error_small() {
        let px: [[f32; 3]; 16] = std::array::from_fn(|i| {
            let v = 0.05 * (1.35f32).powi(i as i32);
            [v, v * 0.5, v * 2.0]
        });
        let back = decode_bc6h_mode11(bc6h_mode11_block(&px));
        for i in 0..16 {
            for c in 0..3 {
                let rel = (back[i][c] - px[i][c]).abs() / px[i][c].max(1e-3);
                assert!(rel < 0.2, "texel {i} channel {c}: {} vs {}", back[i][c], px[i][c]);
            }
        }
    }

    #[test]
    fn srgb_mips_average_in_linear_light() {
        // a black / white checker: its 1 x 1 mip is linear 0.5 = sRGB ~188, not 128 (which would darken)
        let px: Vec<u8> = (0..4).flat_map(|i| if i == 0 || i == 3 { [255u8; 4] } else { [0, 0, 0, 255] }).collect();
        let levels = mip_chain_rgba8(2, 2, &px, TexKind { srgb: true, normal_map: false });
        assert_eq!(levels.len(), 2);
        let v = levels[1].2[0];
        assert!((186..=190).contains(&v), "{v}");
        assert_eq!(levels[1].2[3], 255);
    }

    #[test]
    fn normal_map_mips_stay_unit_length() {
        let px: Vec<u8> = [[255u8, 128, 128, 255], [0, 128, 128, 255], [128, 128, 255, 255], [128, 128, 255, 255]]
            .concat();
        let levels = mip_chain_rgba8(2, 2, &px, TexKind { srgb: false, normal_map: true });
        let t = &levels[1].2;
        let n: Vec<f32> = (0..3).map(|c| t[c] as f32 / 127.5 - 1.0).collect();
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((l - 1.0).abs() < 0.02, "{l}");
    }

    #[test]
    fn par_rows_writes_every_row_once_in_order() {
        for &(rows, len) in &[(1usize, 5usize), (7, 3), (600, 400)] {
            let mut v = vec![0u32; rows * len];
            par_rows(&mut v, len, |y, row| {
                for (x, e) in row.iter_mut().enumerate() {
                    *e += y * 100_000 + x as u32 + 1;
                }
            });
            for (i, e) in v.iter().enumerate() {
                assert_eq!(*e, (i / len) as u32 * 100_000 + (i % len) as u32 + 1);
            }
        }
    }

    #[test]
    fn threaded_mips_match_and_chain_shape_checks() {
        // big enough that par_rows threads level 1; odd sides exercise the repeated edge texels
        let (w, h) = (513u32, 301u32);
        let px: Vec<u8> = (0..w * h * 4).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let kind = TexKind { srgb: true, normal_map: false };
        let chain = mip_chain_rgba8(w, h, &px, kind);
        // level 1 texel (x, y) by hand: the plain 2x2 filter
        let lut = srgb_lut();
        let l1 = &chain[1];
        for &(x, y) in &[(0u32, 0u32), (255, 149), (100, 77)] {
            for c in 0..4usize {
                let mut acc = 0.0f32;
                for sy in [(2 * y).min(h - 1), (2 * y + 1).min(h - 1)] {
                    for sx in [(2 * x).min(w - 1), (2 * x + 1).min(w - 1)] {
                        let b = px[((sy * w + sx) * 4) as usize + c];
                        acc += if c < 3 { lut[b as usize] } else { b as f32 / 255.0 };
                    }
                }
                acc *= 0.25;
                if c < 3 {
                    acc = linear_to_srgb(acc);
                }
                let want = (acc.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                assert_eq!(l1.2[((y * l1.0 + x) * 4) as usize + c], want);
            }
        }
        let levels: Vec<Vec<u8>> = chain.into_iter().map(|l| l.2).collect();
        assert!(chain_shape_ok(&levels, w, h, vk::Format::R8G8B8A8_SRGB));
        assert!(!chain_shape_ok(&levels[..levels.len() - 1], w, h, vk::Format::R8G8B8A8_SRGB));
        assert!(!chain_shape_ok(&levels, w, h, vk::Format::R16G16B16A16_SFLOAT));
        assert!(!chain_shape_ok(&levels, w + 1, h, vk::Format::R8G8B8A8_SRGB));
        // BC chain: block-sized levels down to 1 x 1
        let bc: Vec<Vec<u8>> = (0..10u32)
            .map(|l| vec![0u8; level_bytes(vk::Format::BC7_UNORM_BLOCK, (512 >> l).max(1), (256 >> l).max(1)).unwrap()])
            .collect();
        assert!(chain_shape_ok(&bc, 512, 256, vk::Format::BC7_UNORM_BLOCK));
        assert_eq!(level_bytes(vk::Format::BC6H_UFLOAT_BLOCK, 5, 1), Some(32));
        assert_eq!(level_bytes(vk::Format::R32G32B32A32_SFLOAT, 4, 4), None);
    }

    #[test]
    fn mip_counts_and_flags() {
        assert_eq!(full_mip_count(1, 1), 1);
        assert_eq!(full_mip_count(256, 256), 9);
        assert_eq!(full_mip_count(1920, 1080), 11);
        assert_eq!(mip_extent(1080, 10), 1);
        assert_eq!(TexKind::from_flags(1), TexKind { srgb: true, normal_map: false });
        assert_eq!(TexKind::from_flags(3), TexKind { srgb: false, normal_map: true });
    }

    // --- sparse virtual texture pool (pure parts: no device) ---

    use crate::sparse_tex::{TexFeedback, FEEDBACK_NONE};

    fn sparse_layout(w: u32, h: u32, f: TexFormat) -> TextureLayout {
        TextureLayout::new(TextureDesc { width: w, height: h, format: f }).unwrap()
    }

    #[test]
    fn sparse_features_need_all_three() {
        let all = SparseFeatures { sparse_binding: true, sparse_residency_image2d: true, queue_sparse_binding: true };
        assert!(all.vulkan_sparse());
        for missing in [
            SparseFeatures { sparse_binding: false, ..all },
            SparseFeatures { sparse_residency_image2d: false, ..all },
            SparseFeatures { queue_sparse_binding: false, ..all },
            SparseFeatures::default(),
        ] {
            assert!(!missing.vulkan_sparse(), "{missing:?}");
        }
    }

    #[test]
    fn vk_formats_round_trip() {
        for f in [
            TexFormat::Bc1,
            TexFormat::Bc4,
            TexFormat::Bc5,
            TexFormat::Bc6h,
            TexFormat::Bc7,
            TexFormat::R8,
            TexFormat::Rg8,
            TexFormat::R16f,
            TexFormat::Rgba8,
            TexFormat::R32f,
            TexFormat::Rgba16f,
            TexFormat::Rgba32f,
        ] {
            let lin = vk_format_of(f, false);
            assert_eq!(tex_format_of(lin), Some((f, false)), "{f:?}");
            let s = vk_format_of(f, true);
            let (back, srgb) = tex_format_of(s).unwrap();
            assert_eq!(back, f);
            assert_eq!(srgb, s != lin, "{f:?}: sRGB flag only where an sRGB variant exists");
        }
        assert_eq!(vk_format_of(TexFormat::Bc7, true), vk::Format::BC7_SRGB_BLOCK);
        assert_eq!(tex_format_of(vk::Format::D32_SFLOAT), None);
    }

    #[test]
    fn level_binds_cover_the_level_row_major_with_clipped_edges() {
        // 1000 x 600 RGBA8: 128 x 128 tiles -> level 0 is 8 x 5 tiles, edge tiles 104 wide / 88 tall
        let l = sparse_layout(1000, 600, TexFormat::Rgba8);
        let pages: Vec<u32> = (0..40).map(|i| 1000 + i * 3).collect();
        let b = level_tile_binds(&l, 0, &pages, true).unwrap();
        assert_eq!(b.len(), 40);
        assert_eq!(b[0], SparseTileBind { level: 0, x: 0, y: 0, width: 128, height: 128, memory_offset: Some(1000 * PAGE_BYTES) });
        // tile (7, 0) is the right edge; tile (0, 1) starts the second row
        assert_eq!((b[7].x, b[7].width, b[7].height), (896, 104, 128));
        assert_eq!((b[8].x, b[8].y), (0, 128));
        assert_eq!(b[8].memory_offset, Some(pages[8] as u64 * PAGE_BYTES));
        let last = b[39];
        assert_eq!((last.x, last.y, last.width, last.height), (896, 512, 104, 88));
        // the tiles cover the level exactly once
        let area: u64 = b.iter().map(|t| t.width as u64 * t.height as u64).sum();
        assert_eq!(area, 1000 * 600);
        // unbinds carry no memory
        let u = level_tile_binds(&l, 1, &pages[..12], false).unwrap();
        assert!(u.iter().all(|t| t.memory_offset.is_none() && t.level == 1));
        assert_eq!((u[3].width, u[11].height), (500 - 384, 300 - 256));
    }

    #[test]
    fn level_binds_reject_bad_input() {
        let l = sparse_layout(1024, 1024, TexFormat::Rgba8);
        assert!(level_tile_binds(&l, 0, &[0; 63], true).is_err(), "page count must match the tile count");
        assert!(level_tile_binds(&l, l.first_tail, &[0], true).is_err(), "tail levels are bound opaquely");
    }

    #[test]
    fn mip_tail_binds_one_per_page_last_partial() {
        // 8K BC7: 21 872-byte tail in one page
        let t = mip_tail_binds(0x10_0000, 21_872, &[7], true).unwrap();
        assert_eq!(t, vec![SparseOpaqueBind { resource_offset: 0x10_0000, size: 21_872, memory_offset: Some(7 * PAGE_BYTES) }]);
        // 2.5 pages over 3 scattered pool pages
        let size = 2 * PAGE_BYTES + PAGE_BYTES / 2;
        let t = mip_tail_binds(4096, size, &[9, 2, 30], true).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[1], SparseOpaqueBind { resource_offset: 4096 + PAGE_BYTES, size: PAGE_BYTES, memory_offset: Some(2 * PAGE_BYTES) });
        assert_eq!((t[2].size, t[2].memory_offset), (PAGE_BYTES / 2, Some(30 * PAGE_BYTES)));
        assert_eq!(t.iter().map(|b| b.size).sum::<u64>(), size);
        // extra pages stay unbound; too few pages is an error; no tail = no binds
        assert_eq!(mip_tail_binds(0, 100, &[1, 2, 3], true).unwrap().len(), 1);
        assert!(mip_tail_binds(0, PAGE_BYTES + 1, &[1], true).is_err());
        assert!(mip_tail_binds(0, 0, &[1], true).unwrap().is_empty());
        assert!(mip_tail_binds(0, 100, &[5], false).unwrap()[0].memory_offset.is_none());
    }

    #[test]
    fn frame_plan_unbinds_evictions_before_binds() {
        // pool: 2 tails + one fully streamed 1K RGBA8 (85 pages) + 1 spare
        let mut m = SparseTextureManager::new(SparseTexConfig::new((2 + 85 + 1) * PAGE_BYTES));
        let desc = TextureDesc { width: 1024, height: 1024, format: TexFormat::Rgba8 };
        let a = m.register(desc).unwrap().id;
        let b = m.register(desc).unwrap().id;
        let u = m.update(&[TexFeedback { texture: a, min_requested_mip: 0 }]);
        let (unbind, bind) = plan_sparse_frame(&m, &u.evictions, &u.binds).unwrap();
        assert!(unbind.is_empty());
        assert_eq!(bind.iter().map(|(_, t)| t.len()).sum::<usize>(), 85);
        assert!(bind.iter().all(|(id, t)| *id == a && t.iter().all(|x| x.memory_offset.is_some())));
        // B needs A's pages: A's levels are unbound first, with the exact pages the manager freed
        let u = m.update(&[TexFeedback { texture: b, min_requested_mip: 0 }]);
        assert!(!u.evictions.is_empty());
        let (unbind, bind) = plan_sparse_frame(&m, &u.evictions, &u.binds).unwrap();
        assert_eq!(unbind.len(), u.evictions.len());
        for ((id, tiles), e) in unbind.iter().zip(&u.evictions) {
            assert_eq!(*id, a);
            assert_eq!(tiles.len(), e.pages.len());
            assert!(tiles.iter().all(|t| t.memory_offset.is_none() && t.level == e.level as u32));
        }
        let freed: std::collections::BTreeSet<u64> =
            u.evictions.iter().flat_map(|e| e.pages.iter().map(|&p| p as u64 * PAGE_BYTES)).collect();
        let reused = bind.iter().flat_map(|(_, t)| t.iter().filter_map(|x| x.memory_offset)).filter(|o| freed.contains(o)).count();
        assert!(reused > 0, "freed pages are rebound in the same frame");
        // an unregistered texture's stale evictions are skipped
        let stale = u.evictions.clone();
        m.unregister(a).unwrap();
        let (unbind, _) = plan_sparse_frame(&m, &stale, &[]).unwrap();
        assert!(unbind.is_empty());
        assert_eq!(m.residency_table()[a.slot as usize], FEEDBACK_NONE);
    }
}
