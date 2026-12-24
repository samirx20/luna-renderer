//! What a mesh wears a corner, slid with a drag's amount where it lies on Luna's card: the UV sets past the first and the
//! prim's own values, whose first set grab.rs moves with the points (a bevel pulled, an inset pushed). The press sends the
//! corners that go, each value there and what a unit of the amount adds to it; a move sends one number, and
//! shaders/slide.slang writes the values. The mesh may be dragged on the card, bent there by its bones, or neither.
//!
//! Standard: Blender and Maya show the other sets once the tool is let go; here they go with the first.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;

use crate::deform_gpu::{name_buffers, pipeline, sets, GROUP};
use crate::mem::GpuBuffer;
use crate::vk_ctx::VkContext;

const BINDINGS: usize = 3;
/// The name (rt_set_mesh_primvars' hash) that stands for the mesh's second UV set.
pub const SECOND_UVS: u64 = 0;

/// What slides, as the host packs it (core worn_slide.h).
#[derive(Clone, Debug, Default)]
pub struct Ways {
    /// The host's number for it: the same number, the same ways.
    pub key: u64,
    /// the host's corners that go, below `corners`
    pub corners: u32,
    pub rows: Vec<u32>,
    /// the values by name (`SECOND_UVS`), and for each name a row's two: at the press, by a unit of the amount
    pub names: Vec<u64>,
    pub values: Vec<[f32; 4]>,
}

impl Ways {
    pub fn sound(&self) -> bool {
        !self.rows.is_empty()
            && !self.names.is_empty()
            && self.values.len() == self.names.len() * self.rows.len() * 2
            && self.rows.iter().all(|&c| c < self.corners)
    }

    /// The vertices that go, each with its row. `corner`: the host's corner each vertex stands for.
    pub fn goes(&self, corner: &[u32]) -> Vec<[u32; 2]> {
        let mut row = vec![u32::MAX; self.corners as usize];
        for (i, &c) in self.rows.iter().enumerate() {
            row[c as usize] = i as u32;
        }
        let of = |c: u32| row.get(c as usize).copied().filter(|&r| r != u32::MAX);
        corner.iter().enumerate().filter_map(|(v, &c)| Some([v as u32, of(c)?])).collect()
    }
}

/// Where one of a mesh's values lies: in the second UVs' buffer (two floats a vertex) or in the primvars' (four), and its
/// first element there.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub uv1: bool,
    pub first: u32,
}

struct Held {
    ways: Arc<Ways>,
    count: u32,
    bufs: [GpuBuffer; 2],
    pool: vk::DescriptorPool,
    /// onto the primvars' buffer, onto the second UVs'
    sets: [vk::DescriptorSet; 2],
    far: f32,
    named: bool,
    /// the values don't hold the last move yet
    due: bool,
    /// the drag is over: gone once they lie as at the press
    over: bool,
}

impl Held {
    fn destroy(self, ctx: &VkContext) {
        self.bufs.into_iter().for_each(|b| b.destroy(ctx));
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}

pub struct Slides {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    held: HashMap<u64, Held>,
    /// Let go while a command buffer may still read them: freed at the next wait (`tidy`).
    gone: Vec<Held>,
}

impl Slides {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut me = Slides {
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipe: vk::Pipeline::null(),
            held: HashMap::new(),
            gone: Vec::new(),
        };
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
            let said = |e: vk::Result| format!("sliding UVs on the card: {e}");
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
            me.pipe = pipeline(ctx, me.layout, ("csSlide", include_bytes!(concat!(env!("OUT_DIR"), "/slide.spv")) as &[u8]))?;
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
        self.held.drain().for_each(|(_, h)| h.destroy(ctx));
        self.tidy(ctx);
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    /// Frees what was let go. Nothing queued may still run.
    pub fn tidy(&mut self, ctx: &VkContext) {
        self.gone.drain(..).for_each(|h| h.destroy(ctx));
    }

    pub fn untidy(&self) -> bool {
        !self.gone.is_empty()
    }

    pub fn held_bytes(&self) -> u64 {
        self.held.values().chain(&self.gone).flat_map(|h| &h.bufs).map(|b| b.size).sum()
    }

    pub fn key(&self, mesh: u64) -> Option<u64> {
        self.held.get(&mesh).filter(|h| !h.over).map(|h| h.ways.key)
    }

    pub fn ways(&self, mesh: u64) -> Option<&Arc<Ways>> {
        self.held.get(&mesh).map(|h| &h.ways)
    }

    /// `goes`: `Ways::goes`, not empty. It lies as at the press till its first move.
    pub fn set(&mut self, ctx: &VkContext, mesh: u64, ways: Arc<Ways>, goes: &[[u32; 2]]) -> Result<(), String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let list = GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(goes), usage, false)?;
        let values = match GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(&ways.values), usage, false) {
            Ok(b) => b,
            Err(e) => {
                list.destroy(ctx);
                return Err(e);
            }
        };
        let (pool, two) = match sets(ctx, self.dsl, BINDINGS, 2) {
            Ok(x) => x,
            Err(e) => {
                list.destroy(ctx);
                values.destroy(ctx);
                return Err(e);
            }
        };
        self.forget(mesh);
        let held = Held {
            ways,
            count: goes.len() as u32,
            bufs: [list, values],
            pool,
            sets: [two[0], two[1]],
            far: 0.0,
            named: false,
            due: false,
            over: false,
        };
        self.held.insert(mesh, held);
        Ok(())
    }

    /// The drag's amount now, laid by the next frame. False: nothing of the mesh slides.
    pub fn step(&mut self, mesh: u64, far: f32) -> bool {
        let Some(h) = self.held.get_mut(&mesh).filter(|h| !h.over) else { return false };
        (h.far, h.due) = (far, true);
        true
    }

    /// The drag is over: the values go back to where they were at the press. False: there was none.
    pub fn end(&mut self, mesh: u64) -> bool {
        let Some(h) = self.held.get_mut(&mesh).filter(|h| !h.over) else { return false };
        (h.far, h.due, h.over) = (0.0, true, true);
        true
    }

    /// The mesh is gone, or has other values: what slid is not there any more.
    pub fn forget(&mut self, mesh: u64) {
        self.gone.extend(self.held.remove(&mesh));
    }

    /// A buffer the values lie in was made again, or written with them as they were sent.
    pub fn buffer_changed(&mut self) {
        for h in self.held.values_mut() {
            (h.named, h.due) = (false, true);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    pub fn due(&self) -> HashSet<u64> {
        self.held.iter().filter(|(_, h)| h.due).map(|(&m, _)| m).collect()
    }

    pub fn unnamed(&self, meshes: &[(u64, Vec<Option<Place>>)]) -> bool {
        meshes.iter().any(|(m, _)| self.held.get(m).is_some_and(|h| !h.named))
    }

    /// (When no lay runs.) `primvars` and `uv1`: the buffers the values lie in; one that isn't there is any other.
    pub fn name(&mut self, ctx: &VkContext, meshes: &[(u64, Vec<Option<Place>>)], primvars: vk::Buffer, uv1: vk::Buffer) {
        for (m, _) in meshes {
            if let Some(h) = self.held.get_mut(m).filter(|h| !h.named) {
                name_buffers(ctx, h.sets[0], &[h.bufs[0].buffer, h.bufs[1].buffer, primvars]);
                name_buffers(ctx, h.sets[1], &[h.bufs[0].buffer, h.bufs[1].buffer, uv1]);
                h.named = true;
            }
        }
    }

    /// The values of each of `meshes` written where `Place` says, one after another by nothing: no two are at one place.
    /// What they write is there for what is recorded after the caller's barrier.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, meshes: &[(u64, Vec<Option<Place>>)]) {
        let d = &ctx.device;
        if !meshes.is_empty() {
            unsafe { d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe) };
        }
        for (mesh, places) in meshes {
            let Some(h) = self.held.get(mesh) else { continue };
            for (i, p) in places.iter().enumerate().filter_map(|(i, p)| Some((i, (*p)?))) {
                let push = [h.count, p.first, if p.uv1 { 2 } else { 4 }, (i * h.ways.rows.len() * 2) as u32, h.far.to_bits()];
                unsafe {
                    let set = [h.sets[p.uv1 as usize]];
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &set, &[]);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&push));
                    d.cmd_dispatch(cmd, h.count.div_ceil(GROUP), 1, 1);
                }
            }
        }
    }

    /// `meshes` hold their last move; a drag that is over is gone.
    pub fn done(&mut self, meshes: &[(u64, Vec<Option<Place>>)]) {
        for (m, _) in meshes {
            if let Some(h) = self.held.get_mut(m) {
                h.due = false;
                if h.over {
                    self.forget(*m);
                }
            }
        }
    }
}
