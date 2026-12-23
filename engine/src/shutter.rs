//! Meshes that change shape while the shutter is open (LUNA-NEXT rank 6): each vertex's place, and its normal where it is
//! known, as the shutter opens and as it closes. They are sent to the card once a picture, and shaders/shutter.slang makes
//! each time's vertices of them where the mesh lies: nothing of the mesh is kept here, and a time sends five words.
//!
//! Every command buffer these run in is waited for (renderer.rs `apply_deform_slice`), so what a mesh had can be freed at
//! once.

use std::collections::HashMap;

use ash::vk;

use crate::deform_gpu::{name_buffers, pipeline, sets, GROUP};
use crate::mem::GpuBuffer;
use crate::types::{oct_encode_snorm16, GpuVertex};
use crate::vk_ctx::VkContext;

const KEEP: u32 = 1;
const OWN: u32 = 2;
const NORMALS: u32 = 4;
const BINDINGS: usize = 3;
/// Bytes a vertex: its two ends (a place and a packed normal each), its own.
const ENDS: usize = 32;
const HELD: usize = 16;
/// Workgroups of one dispatch: what every card allows.
const MOST: u32 = 65535;
const PASS: (&str, &[u8]) = ("csShutter", include_bytes!(concat!(env!("OUT_DIR"), "/shutter.spv")) as &[u8]);

/// True when some vertex moves more than `eps` between shutter open and close.
pub fn is_moving(p0: &[[f32; 3]], p1: &[[f32; 3]], eps: f32) -> bool {
    p0.iter().zip(p1.iter()).any(|(a, b)| (0..3).any(|k| (a[k] - b[k]).abs() > eps))
}

struct Moving {
    count: u32,
    normals: bool,
    /// its two ends, its own
    bufs: [GpuBuffer; 2],
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// the vertex buffer holds it at a time of the shutter; its own places and normals are in `bufs[1]`
    apart: bool,
}

impl Moving {
    fn destroy(self, ctx: &VkContext) {
        self.bufs.into_iter().for_each(|b| b.destroy(ctx));
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}

pub struct Shutter {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    moving: HashMap<u64, Moving>,
}

impl Shutter {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut me = Shutter {
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipe: vk::Pipeline::null(),
            moving: HashMap::new(),
        };
        let said = |e: vk::Result| format!("the shutter's times on the card: {e}");
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let made = (|| -> Result<(), String> {
            unsafe {
                me.dsl = ctx
                    .device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                let of = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(20)];
                me.layout = ctx
                    .device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&of).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            me.pipe = pipeline(ctx, me.layout, PASS)?;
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
    pub fn destroy(mut self, ctx: &VkContext) {
        self.moving.drain().for_each(|(_, m)| m.destroy(ctx));
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    pub fn held_bytes(&self) -> u64 {
        self.moving.values().flat_map(|m| &m.bufs).map(|b| b.size).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.moving.is_empty()
    }

    pub fn holds(&self, mesh: u64) -> bool {
        self.moving.contains_key(&mesh)
    }

    pub fn meshes(&self) -> impl Iterator<Item = u64> + '_ {
        self.moving.keys().copied()
    }

    /// `mesh` goes from `p0` to `p1` while the shutter is open, its normals from `n0` to `n1` (both empty: they stay).
    pub fn set(&mut self, ctx: &VkContext, mesh: u64, p0: &[[f32; 3]], p1: &[[f32; 3]], n0: &[[f32; 3]], n1: &[[f32; 3]]) -> Result<(), String> {
        self.forget(ctx, mesh);
        let count = p0.len();
        let normals = n0.len() == count && n1.len() == count;
        if count == 0 || p1.len() != count {
            return Err("the shutter's two ends have other counts".into());
        }
        let mut at = 0;
        let ends = GpuBuffer::new_device_with(ctx, (count * ENDS) as u64, ENDS, vk::BufferUsageFlags::STORAGE_BUFFER, false, |run| {
            for out in run.chunks_exact_mut(ENDS) {
                let normal = |n: &[[f32; 3]]| if normals { oct_encode_snorm16(n[at]) } else { 0 };
                let place = |p: [f32; 3]| p.map(f32::to_bits);
                let ([a, b, c], [d, e, f]) = (place(p0[at]), place(p1[at]));
                out.copy_from_slice(bytemuck::cast_slice(&[a, b, c, normal(n0), d, e, f, normal(n1)]));
                at += 1;
            }
        })?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let own = match GpuBuffer::new(ctx, (count * HELD) as u64, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
            Ok(b) => b,
            Err(e) => {
                ends.destroy(ctx);
                return Err(e);
            }
        };
        match sets(ctx, self.dsl, BINDINGS, 1) {
            Ok((pool, set)) => {
                let m = Moving { count: count as u32, normals, bufs: [ends, own], pool, set: set[0], apart: false };
                self.moving.insert(mesh, m);
                Ok(())
            }
            Err(e) => {
                ends.destroy(ctx);
                own.destroy(ctx);
                Err(e)
            }
        }
    }

    /// `mesh` changes no more. False: it did not.
    pub fn forget(&mut self, ctx: &VkContext, mesh: u64) -> bool {
        let m = self.moving.remove(&mesh);
        let was = m.is_some();
        if let Some(m) = m {
            m.destroy(ctx);
        }
        was
    }

    /// The vertices of `mesh`, of which there are `count`, can be made for a time.
    pub fn fits(&self, mesh: u64, count: u32) -> bool {
        self.moving.get(&mesh).is_some_and(|m| m.count == count)
    }

    /// Some mesh lies in the vertex buffer as it is at a time of the shutter.
    pub fn any_apart(&self) -> bool {
        self.moving.values().any(|m| m.apart)
    }

    /// Each of `meshes` ((mesh, its first vertex)) as it is at `t` (0..1; < 0: as it was sent), into `vertices`. The caller
    /// puts a barrier before and after, waits for the command buffer, and then says `done`.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, vertices: vk::Buffer, meshes: &[(u64, u32)], t: f32) {
        unsafe { ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe) };
        for (id, base) in meshes {
            let Some(m) = self.moving.get(id) else { continue };
            let flags = match (t < 0.0, m.apart) {
                // (it lies as it was sent)
                (true, false) => continue,
                (true, true) => OWN,
                (false, apart) => (if apart { 0 } else { KEEP }) | (if m.normals { NORMALS } else { 0 }),
            };
            name_buffers(ctx, m.set, &[m.bufs[0].buffer, m.bufs[1].buffer, vertices]);
            unsafe { ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[m.set], &[]) };
            let mut first = 0;
            while first < m.count {
                let groups = (m.count - first).div_ceil(GROUP).min(MOST);
                let push = [*base, first, m.count, flags, t.clamp(0.0, 1.0).to_bits()];
                unsafe {
                    ctx.device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&push));
                    ctx.device.cmd_dispatch(cmd, groups, 1, 1);
                }
                first += groups * GROUP;
            }
        }
    }

    /// What `record` recorded for `meshes` at `t` has run.
    pub fn done(&mut self, meshes: &[(u64, u32)], t: f32) {
        for (id, _) in meshes {
            if let Some(m) = self.moving.get_mut(id) {
                m.apart = t >= 0.0;
            }
        }
    }

    /// Vertices of `mesh` read off the card at a time of the shutter, made its own again.
    pub fn as_sent(&self, ctx: &VkContext, mesh: u64, vertices: &mut [GpuVertex]) -> Result<(), String> {
        let Some(m) = self.moving.get(&mesh).filter(|m| m.apart && m.count as usize == vertices.len()) else { return Ok(()) };
        let own: Vec<[u32; HELD / 4]> = m.bufs[1].read(ctx, 0, vertices.len())?;
        for (v, o) in vertices.iter_mut().zip(own) {
            v.pos = [o[0], o[1], o[2]].map(f32::from_bits);
            v.normal_oct = o[3];
        }
        Ok(())
    }
}

/// What shaders/shutter.slang makes of `own` at `t`: the tests hold the card to it.
#[cfg(test)]
pub fn at(own: &[GpuVertex], p0: &[[f32; 3]], p1: &[[f32; 3]], n0: &[[f32; 3]], n1: &[[f32; 3]], t: f32) -> Vec<GpuVertex> {
    let lerp = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t) };
    let mut out = own.to_vec();
    for (i, v) in out.iter_mut().enumerate() {
        v.pos = lerp(p0[i], p1[i]);
        if n0.len() == own.len() && n1.len() == own.len() {
            let n = lerp(n0[i], n1[i]);
            let l2: f32 = n.iter().map(|x| x * x).sum();
            if l2 > 1e-24 && l2.is_finite() {
                v.normal_oct = oct_encode_snorm16(n.map(|x| x / l2.sqrt()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_real_motion_counts() {
        let a = vec![[0.0, 0.0, 0.0]; 3];
        let mut b = a.clone();
        assert!(!is_moving(&a, &b, 1e-6));
        b[2][1] = 1e-3;
        assert!(is_moving(&a, &b, 1e-6));
    }
}
