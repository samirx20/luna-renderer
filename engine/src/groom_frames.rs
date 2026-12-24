//! What a skinned mesh does to the hair on it, worked out on the card from the points deform_gpu.rs has just bent
//! (shaders/groom_frames.slang): the turns strand_ride.rs lays strands by. The lists it reads are sent once with the
//! first coat on it, and are on the card alone from then on; a pose sends nothing for the hair. The skin's 30,000 turns were 1.4 MB a picture, and before them the skin's
//! points had to come back to the processor.
//!
//! Standard: Unreal's Groom reads the skinned root triangles on the card (its "root UV" binding), after the skin cache.

use ash::vk;

use crate::mem::GpuBuffer;
use crate::strand_ride::{bind, one_set, pipeline};
use crate::vk_ctx::VkContext;

/// Threads a group.
const GROUP: u32 = 64;
const BINDINGS: u32 = 3;

/// Each skin point the roots stand between, as csGroomFrames reads it: the rig's point it is, the triangles and the
/// neighbours round it, its frame at rest. One block of 4-byte words (core groom_ride.h CardRide::skin).
#[derive(Debug)]
pub struct RideSkin {
    words: Vec<u32>,
    push: [u32; 6],
}

impl RideSkin {
    /// The block of `places` places on a rig of `points` points. None: a list is not as long as another says, or names a
    /// point that is not there: a kernel reads what it is told to.
    pub fn read(words: Vec<u32>, places: usize, points: u32) -> Option<Self> {
        let n = places;
        if n == 0 || n > 65535 * GROUP as usize || words.len() > u32::MAX as usize || words.len() < n * 12 + 2 {
            return None;
        }
        let (tri_at, near_at, rest_at, tris) = (n, 2 * n + 1, 3 * n + 2, 12 * n + 2);
        let rises = |s: &[u32]| s[0] == 0 && s.windows(2).all(|w| w[0] <= w[1]);
        let (tri_starts, near_starts) = (&words[tri_at..near_at], &words[near_at..rest_at]);
        if !rises(tri_starts) || !rises(near_starts) {
            return None;
        }
        let near = tris + tri_starts[n] as usize * 2;
        if words.len() != near + near_starts[n] as usize * 2 {
            return None;
        }
        let there = |p: &u32| *p < points;
        if !words[..n].iter().all(there) || !words[tris..near].iter().all(there) || !words[near..].iter().step_by(2).all(there) {
            return None;
        }
        let push = [n as u32, tri_at as u32, near_at as u32, rest_at as u32, tris as u32, near as u32];
        Some(RideSkin { words, push })
    }

    pub fn places(&self) -> usize {
        self.push[0] as usize
    }

    /// csGroomFrames on the processor: each place's turn and where it is, the rig's points being `points`.
    pub fn turns(&self, points: &[[f32; 4]]) -> Vec<[f32; 12]> {
        type V3 = glam::Vec3;
        let w = &self.words;
        let [n, tri_at, near_at, rest_at, tris, near] = self.push.map(|x| x as usize);
        let p = |at: usize| V3::from_slice(&points[w[at] as usize][..3]);
        let rest = |at: usize| V3::new(f32::from_bits(w[at]), f32::from_bits(w[at + 1]), f32::from_bits(w[at + 2]));
        let unit = |v: V3, other: V3| if v.length() > 1e-18 { v / v.length() } else { other };
        (0..n)
            .map(|u| {
                let o = p(u);
                let round = w[tri_at + u] as usize..w[tri_at + u + 1] as usize;
                let normal = unit(round.map(|q| (p(tris + q * 2) - o).cross(p(tris + q * 2 + 1) - o)).sum(), V3::Y);
                let round = w[near_at + u] as usize..w[near_at + u + 1] as usize;
                let t: V3 = round.map(|q| f32::from_bits(w[near + q * 2 + 1]) * (p(near + q * 2) - o)).sum();
                let side = if normal.x.abs() < 0.9 { V3::X } else { V3::Y };
                let t = unit(t - t.dot(normal) * normal, normal.cross(side).normalize());
                let s = normal.cross(t);
                let r = rest_at + u * 9;
                let mut out = [0.0; 12];
                for k in 0..3 {
                    let row = t[k] * rest(r) + s[k] * rest(r + 3) + normal[k] * rest(r + 6);
                    out[k * 4..k * 4 + 4].copy_from_slice(&[row.x, row.y, row.z, o[k]]);
                }
                out
            })
            .collect()
    }
}

/// The kernel.
pub struct GroomFrames {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
}

/// A skin's lists on the card.
pub struct OnSkin {
    push: [u32; 6],
    words: GpuBuffer,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl OnSkin {
    pub fn bytes(&self) -> u64 {
        self.words.size
    }

    /// What it was sent as, for the processor.
    pub fn read(&self, ctx: &VkContext) -> Result<RideSkin, String> {
        let words = self.words.read(ctx, 0, self.words.size as usize / 4)?;
        Ok(RideSkin { words, push: self.push })
    }

    pub fn destroy(self, ctx: &VkContext) {
        self.words.destroy(ctx);
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }

    /// Reads the rig's points in `points`, writes the turns in `turns`. Nothing that runs uses it.
    pub fn name(&self, ctx: &VkContext, points: vk::Buffer, turns: vk::Buffer) {
        bind(ctx, self.set, &[(0, points), (1, self.words.buffer), (2, turns)]);
    }
}

impl GroomFrames {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let d = &ctx.device;
        let said = |e: vk::Result| format!("groom frames: {e}");
        let mut me = GroomFrames { dsl: vk::DescriptorSetLayout::null(), layout: vk::PipelineLayout::null(), pipe: vk::Pipeline::null() };
        let made = (|| -> Result<(), String> {
            unsafe {
                me.dsl = d
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                let of = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(24)];
                me.layout = d
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&of).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            me.pipe = pipeline(ctx, me.layout, "csGroomFrames", include_bytes!(concat!(env!("OUT_DIR"), "/groom_frames.spv")))?;
            Ok(())
        })();
        match made {
            Ok(()) => Ok(me),
            Err(e) => {
                me.destroy(ctx);
                Err(e)
            }
        }
    }

    /// (A null handle is nothing to destroy.)
    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    pub fn send(&self, ctx: &VkContext, skin: &RideSkin) -> Result<OnSkin, String> {
        let words = GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(&skin.words), vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        match one_set(ctx, self.dsl) {
            Ok((pool, set)) => Ok(OnSkin { push: skin.push, words, pool, set }),
            Err(e) => {
                words.destroy(ctx);
                Err(e)
            }
        }
    }

    /// The turns of `on`, in `cmd`, there for the dispatches after it.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, on: &OnSkin) {
        let d = &ctx.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[on.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&on.push));
            d.cmd_dispatch(cmd, on.push[0].div_ceil(GROUP), 1, 1);
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }
}
