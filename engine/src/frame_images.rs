//! The view's full-size images, each made by the first frame that needs it. Solid, Wireframe and Material show two
//! (colour and depth); the path tracer adds five, the live Rendered view fifteen, four of
//! them the path tracer's too. A window that never opened Rendered holds 20 bytes a pixel here, not the live view's 180.

use crate::mem::{GpuBuffer, GpuImage};
use crate::vk_ctx::VkContext;
use ash::vk;

/// An image only the path tracer or the live Rendered view uses (common.slang bindings 10..26, 67..69).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Img {
    /// The mean's diffuse part; the live view's emission + transmission
    Accum,
    Albedo,
    Normal,
    /// The mean's glossy part; the live view's position + instance
    PosObj,
    /// The path tracer's sample counts and error
    Moments,
    Motion,
    ScratchA,
    DiffHist,
    SpecHist,
    DiffRaw,
    SpecRaw,
    PrevNormDepth,
    ScratchB,
    /// composite.slang gTaaHistA / B, ping-ponged by frame
    TaaA,
    TaaB,
    /// gbuf_material.slang gGbufExtra (the rest of each pixel's material, packed)
    Extra,
}

const COUNT: usize = 16;

/// Every one of them, in order.
const ALL: &[Img; COUNT] = &[
    Img::Accum,
    Img::Albedo,
    Img::Normal,
    Img::PosObj,
    Img::Moments,
    Img::Motion,
    Img::ScratchA,
    Img::DiffHist,
    Img::SpecHist,
    Img::DiffRaw,
    Img::SpecRaw,
    Img::PrevNormDepth,
    Img::ScratchB,
    Img::TaaA,
    Img::TaaB,
    Img::Extra,
];

/// The live Rendered view (ReSTIR + SVGF).
pub const LIVE: &[Img] = &[
    Img::Accum,
    Img::Albedo,
    Img::Normal,
    Img::PosObj,
    Img::Motion,
    Img::ScratchA,
    Img::DiffHist,
    Img::SpecHist,
    Img::DiffRaw,
    Img::SpecRaw,
    Img::PrevNormDepth,
    Img::ScratchB,
    Img::TaaA,
    Img::TaaB,
    Img::Extra,
];

/// A path-traced frame: the still view, a render.
pub const TRACED: &[Img] = &[Img::Accum, Img::Albedo, Img::Normal, Img::PosObj, Img::Moments];

/// A path-traced frame that hands DLSS-RR its guides (wavefront.slang dlssRr).
pub const DLSS: &[Img] = &[
    Img::Accum,
    Img::Albedo,
    Img::Normal,
    Img::PosObj,
    Img::Moments,
    Img::Motion,
    Img::ScratchA,
    Img::DiffHist,
    Img::SpecHist,
];

/// What the live view's next frame reads of its last one. One made anew holds nothing: the history starts over.
pub const HISTORY: &[Img] = &[Img::DiffHist, Img::SpecHist, Img::PrevNormDepth, Img::TaaA, Img::TaaB];

/// The still view while its clean picture is shown: the path tracer's, and the live view's history for when it moves
/// again. What the live view writes afresh each frame goes.
pub const HELD_STILL: &[Img] = &[
    Img::Accum,
    Img::Albedo,
    Img::Normal,
    Img::PosObj,
    Img::Moments,
    Img::DiffHist,
    Img::SpecHist,
    Img::PrevNormDepth,
    Img::TaaA,
    Img::TaaB,
];

/// Bytes a pixel of what every view shows: RGBA32F colour and R32F depth.
pub const SHOWN_BYTES: u64 = 20;

/// Pictures in a row without shadow maps (Solid, Wireframe, Rendered) after which Material's are given back.
pub const UNSHADOWED_PICTURES_LET_GO: u32 = 8;

/// Pictures of a still Solid, Wireframe or Material view in a row after which Rendered's memory is given back. More
/// than one, so that a split view with a Rendered pane, or one look, does not make it again for each picture.
pub const RASTER_PICTURES_LET_GO: u32 = 8;

impl Img {
    pub fn format(self) -> vk::Format {
        match self {
            Img::Accum | Img::Albedo | Img::Normal | Img::PosObj | Img::Moments => vk::Format::R32G32B32A32_SFLOAT,
            Img::Extra => vk::Format::R32G32B32A32_UINT,
            _ => vk::Format::R16G16B16A16_SFLOAT,
        }
    }

    pub fn bytes(self) -> u64 {
        if self.format() == vk::Format::R16G16B16A16_SFLOAT { 8 } else { 16 }
    }

    fn usage(self) -> vk::ImageUsageFlags {
        let used = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        match self {
            // read back too (a render's passes, the denoiser's guides)
            Img::Accum | Img::Albedo | Img::Normal | Img::PosObj => {
                used | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
            }
            _ => used,
        }
    }
}

/// Bytes a pixel of a view holding `set` (what it shows included).
pub fn bytes_per_px(set: &[Img]) -> u64 {
    SHOWN_BYTES + set.iter().map(|i| i.bytes()).sum::<u64>()
}

pub struct FrameTargets {
    pub width: u32,
    pub height: u32,
    pub out_color: GpuImage,
    pub out_depth: GpuImage,
    images: [Option<GpuImage>; COUNT],
    /// the picture and its depth for the processor: only for whoever reads them (a window shares the images themselves)
    shown: Option<(GpuBuffer, GpuBuffer)>,
    pub readback_aux: Option<GpuBuffer>,
    pub readback_diff: Option<GpuBuffer>,
    pub readback_spec: Option<GpuBuffer>,
    pub readback_normal: Option<GpuBuffer>,
}

impl FrameTargets {
    // Prefer HOST_CACHED (Write-Back CPU RAM) for readback buffers: reading from uncached WC memory on NVIDIA
    // Windows costs ~65 ms/frame vs ~0.4 ms/frame from HOST_CACHED!
    fn alloc_host_readback(ctx: &VkContext, sz: u64, usage: vk::BufferUsageFlags) -> Result<GpuBuffer, String> {
        let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let fallback_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        GpuBuffer::new(ctx, sz, usage, cached_flags, false)
            .or_else(|_| GpuBuffer::new(ctx, sz, usage, fallback_flags, false))
    }

    /// The two images every view shows; the rest is `ensure`'s.
    pub fn new(ctx: &VkContext, width: u32, height: u32, export_win32: bool) -> Result<Self, String> {
        let usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        let out_color = GpuImage::new_2d(ctx, width, height, vk::Format::R32G32B32A32_SFLOAT, usage, export_win32)?;
        let out_depth = GpuImage::new_2d(ctx, width, height, vk::Format::R32_SFLOAT, usage, export_win32)?;
        to_general(ctx, &[out_color.image, out_depth.image])?;
        Ok(Self {
            width,
            height,
            out_color,
            out_depth,
            images: std::array::from_fn(|_| None),
            shown: None,
            readback_aux: None,
            readback_diff: None,
            readback_spec: None,
            readback_normal: None,
        })
    }

    /// The shown picture's readback buffers made, before a frame that copies into them.
    pub fn ensure_shown(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.shown.is_none() {
            let px = (self.width as u64) * (self.height as u64);
            let color = Self::alloc_host_readback(ctx, px * 16, vk::BufferUsageFlags::TRANSFER_DST)?;
            let depth = match Self::alloc_host_readback(ctx, px * 4, vk::BufferUsageFlags::TRANSFER_DST) {
                Ok(b) => b,
                Err(e) => {
                    color.destroy(ctx);
                    return Err(e);
                }
            };
            self.shown = Some((color, depth));
        }
        Ok(())
    }

    /// The shown picture's (colour, depth) buffers.
    pub fn shown(&self) -> Result<(&GpuBuffer, &GpuBuffer), String> {
        self.shown.as_ref().map(|(c, d)| (c, d)).ok_or_else(|| "the picture was not read back".into())
    }

    pub fn get(&self, img: Img) -> Option<&GpuImage> {
        self.images[img as usize].as_ref()
    }

    pub fn need(&self, img: Img) -> Result<&GpuImage, String> {
        self.get(img).ok_or_else(|| format!("the frame image {img:?} is missing"))
    }

    /// Bytes on the card.
    pub fn held_bytes(&self) -> u64 {
        let more = self.images.iter().flatten().map(|i| i.alloc_size).sum::<u64>();
        self.out_color.alloc_size + self.out_depth.alloc_size + more
    }

    pub fn has(&self, set: &[Img]) -> bool {
        set.iter().all(|&i| self.get(i).is_some())
    }

    /// Whether it holds an image that is not in `set`.
    pub fn has_beyond(&self, set: &[Img]) -> bool {
        ALL.iter().any(|i| self.get(*i).is_some() && !set.contains(i))
    }

    /// Makes what is missing of `set`; true when something was (the descriptor set must name it then).
    pub fn ensure(&mut self, ctx: &VkContext, set: &[Img]) -> Result<bool, String> {
        let mut made: Vec<(Img, GpuImage)> = Vec::new();
        let mut failed = None;
        for &i in set.iter().filter(|&&i| self.get(i).is_none()) {
            match GpuImage::new_2d(ctx, self.width, self.height, i.format(), i.usage(), false) {
                Ok(im) => made.push((i, im)),
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        if made.is_empty() && failed.is_none() {
            return Ok(false);
        }
        if failed.is_none() {
            let new: Vec<vk::Image> = made.iter().map(|(_, im)| im.image).collect();
            failed = to_general(ctx, &new).err();
        }
        if let Some(e) = failed {
            for (_, im) in made {
                im.destroy(ctx);
            }
            return Err(e);
        }
        for (i, im) in made {
            self.images[i as usize] = Some(im);
        }
        Ok(true)
    }

    /// Frees every image not in `set`. The caller has the device idle and writes the descriptor set again.
    pub fn keep_only(&mut self, ctx: &VkContext, set: &[Img]) {
        for &i in ALL.iter().filter(|i| !set.contains(i)) {
            if let Some(im) = self.images[i as usize].take() {
                im.destroy(ctx);
            }
        }
    }

    pub fn ensure_aux_readbacks(
        &mut self,
        ctx: &VkContext,
        need_albedo_normal: bool,
        need_diff_spec: bool,
    ) -> Result<(), String> {
        let bytes = (self.width as u64) * (self.height as u64) * 16;
        for (needed, buf) in [
            (need_albedo_normal, &mut self.readback_aux),
            (need_albedo_normal, &mut self.readback_normal),
            (need_diff_spec, &mut self.readback_diff),
            (need_diff_spec, &mut self.readback_spec),
        ] {
            if needed && buf.is_none() {
                *buf = Some(Self::alloc_host_readback(ctx, bytes, vk::BufferUsageFlags::TRANSFER_DST)?);
            }
        }
        Ok(())
    }

    /// Frees the processor's copies: made again for the next picture read back.
    pub fn drop_readbacks(&mut self, ctx: &VkContext) {
        let aux = [self.readback_aux.take(), self.readback_diff.take(), self.readback_spec.take(), self.readback_normal.take()];
        let (color, depth) = self.shown.take().unzip();
        for b in aux.into_iter().chain([color, depth]).flatten() {
            b.destroy(ctx);
        }
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        self.keep_only(ctx, &[]);
        self.drop_readbacks(ctx);
        self.out_color.destroy(ctx);
        self.out_depth.destroy(ctx);
    }
}

/// New storage images into the layout they stay in.
fn to_general(ctx: &VkContext, images: &[vk::Image]) -> Result<(), String> {
    ctx.submit_one_shot(|cmd| {
        for &img in images {
            GpuImage::transition(ctx, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_image_has_its_own_place() {
        for (at, &i) in ALL.iter().enumerate() {
            assert_eq!(i as usize, at);
        }
    }

    /// Bytes a pixel each view holds. Before: 132 in every mode, 196 once Rendered had been live.
    #[test]
    fn a_view_holds_only_what_it_draws_with() {
        assert_eq!(bytes_per_px(&[]), 20);
        assert_eq!(bytes_per_px(TRACED), 100);
        assert_eq!(bytes_per_px(DLSS), 132);
        assert_eq!(bytes_per_px(HELD_STILL), 140);
        assert_eq!(bytes_per_px(LIVE), 180);
        // a 1920 x 1080 window in Solid or Material: 41 MB, was 273
        assert_eq!(bytes_per_px(&[]) * 1920 * 1080, 41_472_000);
    }

    /// The live view's reservoirs, bytes a pixel: two frames of direct light, two of bounce light (was 96 + 240).
    #[test]
    fn the_live_view_keeps_four_small_reservoirs_a_pixel() {
        let direct = 2 * std::mem::size_of::<crate::types::DiReservoir>();
        let bounce = 2 * std::mem::size_of::<crate::types::GiStored>();
        assert_eq!((direct, bounce), (96, 96));
    }

    #[test]
    fn a_still_view_keeps_the_history_the_next_move_reads() {
        assert!(HISTORY.iter().all(|i| HELD_STILL.contains(i)));
        // and the path tracer, drawing the still view meanwhile, writes in none of it
        assert!(!HISTORY.iter().any(|i| TRACED.contains(i)));
        assert!(TRACED.iter().all(|i| HELD_STILL.contains(i) && DLSS.contains(i)));
    }
}
