//! A clay's ray tracing tree while it is sculpted: in parts, a tree for each run of `PART` triangles, of which a dab has
//! only those built that it wrote in. They are built ahead of the frame, where they lie, on the frame's own queue: nothing
//! waits, and their addresses stay, so the TLAS over them is brought to them in place (accel.rs `Tlas::refit`). Every part
//! is an instance of its own beside the clay's (`spread`), with the clay's own index as its custom index and its first
//! triangle as its record offset, so a hit is told by the clay and its triangle whichever part it is in (common.slang
//! CANDIDATE_PRIM, COMMITTED_PRIM): the picture is the whole tree's.
//!
//! Once the clay rests the whole tree is made aside (`begin_whole`), compacted, and traced from then on; the parts go.
//!
//! Standard: Unreal's Nanite and Unity's terrain keep a tree a cluster or a tile of triangles and build those that changed.

use ash::vk;

use crate::accel::{Blas, BlasInput};
use crate::mem::GpuBuffer;
use crate::vk_ctx::VkContext;

/// Triangles of a part. A block of clay has up to some thousands, and blocks lie in order of place: a dab is in a few parts.
pub const PART: u32 = 1 << 14;
/// Triangles a clay in parts may have: a record offset has 24 bits.
pub const MOST_TRIS: u32 = 1 << 24;
/// Parts built side by side, each with working memory of its own.
const AT_ONCE: usize = 16;

/// Runs of triangles: the first, and how many.
pub type Runs = Vec<(u32, u32)>;

fn cut(tris: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..tris.div_ceil(PART)).map(move |k| (k * PART, PART.min(tris - k * PART)))
}

/// The parts a run of triangles is in.
fn parts_of((first, count): (u32, u32)) -> std::ops::Range<usize> {
    if count == 0 {
        return 0..0;
    }
    (first / PART) as usize..((first + count - 1) / PART) as usize + 1
}

struct Part {
    first: u32,
    tris: u32,
    handle: vk::AccelerationStructureKHR,
    address: vk::DeviceAddress,
    stale: bool,
}

/// The whole tree on its way.
struct Whole {
    blas: Blas,
    scratch: GpuBuffer,
    /// What it takes once compacted.
    size: vk::QueryPool,
    /// The submission it is built in (VkContext::last_upload).
    at: u64,
    /// Whether the clay is still as it was then.
    holds: bool,
}

impl Whole {
    fn destroy(self, ctx: &VkContext) {
        self.blas.destroy(ctx);
        self.scratch.destroy(ctx);
        unsafe { ctx.device.destroy_query_pool(self.size, None) };
    }
}

pub struct ClayTree {
    /// Every part's structure, and the working memory of `at_once` of them, `step` bytes each.
    buffer: GpuBuffer,
    scratch: GpuBuffer,
    step: u64,
    at_once: usize,
    parts: Vec<Part>,
    whole: Option<Whole>,
}

type Geometry = [vk::AccelerationStructureGeometryKHR<'static>; 1];

fn build_info<'a>(geometry: &'a Geometry, flags: vk::BuildAccelerationStructureFlagsKHR) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(flags)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(geometry)
}

fn whole_flags() -> vk::BuildAccelerationStructureFlagsKHR {
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
}

/// The bytes of a structure of `tris` triangles, and of the working memory its build takes.
fn sizes(ctx: &VkContext, input: &BlasInput, tris: u32, flags: vk::BuildAccelerationStructureFlagsKHR) -> (u64, u64) {
    let geometry = [input.geometry()];
    let mut s = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        ctx.accel_struct.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info(&geometry, flags),
            &[tris],
            &mut s,
        );
    }
    (s.acceleration_structure_size.next_multiple_of(256), s.build_scratch_size.next_multiple_of(256).max(256))
}

fn working_memory(ctx: &VkContext, bytes: u64) -> Result<GpuBuffer, String> {
    GpuBuffer::new(ctx, bytes + 256, vk::BufferUsageFlags::STORAGE_BUFFER, vk::MemoryPropertyFlags::DEVICE_LOCAL, true)
}

/// What a structure's build wrote is seen by what comes next in the same command buffer.
fn after_build(ctx: &VkContext, cmd: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

impl ClayTree {
    /// The parts of the clay `input` is, none built yet.
    pub fn new(ctx: &VkContext, input: &BlasInput) -> Result<Self, String> {
        let flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
        let runs: Runs = cut(input.count()).collect();
        let Some(&(_, full)) = runs.first() else { return Err("a clay of no triangles in parts".into()) };
        // (one of fewer triangles takes no more: Vulkan spec, vkGetAccelerationStructureBuildSizesKHR)
        let (most, step) = sizes(ctx, input, full, flags);
        let at_once = runs.len().min(AT_ONCE);
        let scratch = working_memory(ctx, step * at_once as u64)?;
        let buffer = GpuBuffer::new(
            ctx,
            most * runs.len() as u64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        );
        let buffer = match buffer {
            Ok(b) => b,
            Err(e) => {
                scratch.destroy(ctx);
                return Err(e);
            }
        };
        let mut me = ClayTree { buffer, scratch, step, at_once, parts: Vec::with_capacity(runs.len()), whole: None };
        for (k, (first, tris)) in runs.into_iter().enumerate() {
            let ci = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(me.buffer.buffer)
                .offset(k as u64 * most)
                .size(most)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
            match unsafe { ctx.accel_struct.create_acceleration_structure(&ci, None) } {
                Ok(handle) => me.parts.push(Part { first, tris, handle, address: crate::accel::address_of(ctx, handle), stale: true }),
                Err(e) => {
                    me.destroy(ctx);
                    return Err(format!("create_acceleration_structure (a clay's part): {e}"));
                }
            }
        }
        Ok(me)
    }

    /// Triangles were written: `runs` of them, or all may have moved (None).
    pub fn touch(&mut self, runs: Option<&[(u32, u32)]>) {
        if let Some(w) = self.whole.as_mut() {
            w.holds = false;
        }
        match runs {
            None => self.parts.iter_mut().for_each(|p| p.stale = true),
            Some(runs) => {
                for k in runs.iter().flat_map(|r| parts_of(*r)) {
                    if let Some(p) = self.parts.get_mut(k) {
                        p.stale = true;
                    }
                }
            }
        }
    }

    /// How many parts are to be built, and how many there are.
    pub fn stale(&self) -> (usize, usize) {
        (self.parts.iter().filter(|p| p.stale).count(), self.parts.len())
    }

    /// Records the build of every part written in since its last. The caller puts the barriers round it, and says `built`
    /// once it is queued.
    ///
    /// # Safety
    /// `cmd` is recording; `input` is the clay the parts were cut from, its buffers there until it has run.
    pub unsafe fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, input: &BlasInput) {
        let stale: Vec<&Part> = self.parts.iter().filter(|p| p.stale).collect();
        let scratch = (self.scratch.device_address + 255) & !255;
        for (k, lot) in stale.chunks(self.at_once).enumerate() {
            if k > 0 {
                after_build(ctx, cmd); // (the same working memory)
            }
            let geometry: Vec<Geometry> = lot.iter().map(|p| [input.run(p.first, p.tris).geometry()]).collect();
            let ranges: Vec<[vk::AccelerationStructureBuildRangeInfoKHR; 1]> =
                lot.iter().map(|p| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(p.tris)]).collect();
            let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR> = lot
                .iter()
                .zip(&geometry)
                .enumerate()
                .map(|(i, (p, g))| {
                    build_info(g, vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
                        .dst_acceleration_structure(p.handle)
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch + i as u64 * self.step })
                })
                .collect();
            let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = ranges.iter().map(|r| &r[..]).collect();
            unsafe { ctx.accel_struct.cmd_build_acceleration_structures(cmd, &infos, &ranges) };
        }
    }

    pub fn built(&mut self) {
        self.parts.iter_mut().for_each(|p| p.stale = false);
    }

    /// The parts as instances after the scene's own, for each of the clay's (`slots`).
    pub fn spread(&self, slots: std::ops::Range<u32>, to: &mut Vec<vk::AccelerationStructureInstanceKHR>) {
        for slot in slots {
            let Some(&of) = to.get(slot as usize) else { continue };
            let flags = of.instance_shader_binding_table_record_offset_and_flags.high_8();
            to.extend(self.parts.iter().map(|p| vk::AccelerationStructureInstanceKHR {
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(p.first, flags),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: p.address },
                ..of
            }));
        }
    }

    /// The whole tree is being made, or there.
    pub fn whole_begun(&self) -> bool {
        self.whole.is_some()
    }

    /// The whole tree's build queued behind all that is on the queue; nothing waits. False: the card hasn't the room, and
    /// the parts stay.
    pub fn begin_whole(&mut self, ctx: &VkContext, input: &BlasInput) -> Result<bool, String> {
        let (bytes, work) = sizes(ctx, input, input.count(), whole_flags());
        if self.whole.is_some() || bytes + work > ctx.vram_free_headroom() {
            return Ok(false);
        }
        let scratch = working_memory(ctx, work)?;
        let blas = match Blas::unbuilt(ctx, bytes) {
            Ok(b) => b,
            Err(e) => {
                scratch.destroy(ctx);
                return Err(e);
            }
        };
        let ask = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(1);
        let size = match unsafe { ctx.device.create_query_pool(&ask, None) } {
            Ok(q) => q,
            Err(e) => {
                blas.destroy(ctx);
                scratch.destroy(ctx);
                return Err(format!("a clay's whole tree: {e}"));
            }
        };
        let geometry = [input.geometry()];
        let info = build_info(&geometry, whole_flags())
            .dst_acceleration_structure(blas.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: (scratch.device_address + 255) & !255 });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(input.count())];
        let queued = ctx.submit_ahead(None, |cmd| unsafe {
            ctx.device.cmd_reset_query_pool(cmd, size, 0, 1);
            crate::accel::around_builds(ctx, cmd, || {
                ctx.accel_struct.cmd_build_acceleration_structures(cmd, &[info], &[&range]);
                after_build(ctx, cmd);
                ctx.accel_struct.cmd_write_acceleration_structures_properties(
                    cmd,
                    &[blas.handle],
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    size,
                    0,
                );
            });
        });
        let w = Whole { blas, scratch, size, at: ctx.last_upload(), holds: true };
        if let Err(e) = queued {
            w.destroy(ctx);
            return Err(e);
        }
        self.whole = Some(w);
        Ok(true)
    }

    /// Whether the whole tree is made and the clay's as it is. One the clay has left meanwhile is let go, once it is made.
    pub fn whole_ready(&mut self, ctx: &VkContext) -> bool {
        let Some(w) = self.whole.as_ref() else { return false };
        ctx.reclaim_uploads(false);
        if ctx.oldest_upload().is_some_and(|o| w.at >= o) {
            return false;
        }
        if !w.holds {
            if let Some(w) = self.whole.take() {
                w.destroy(ctx);
            }
            return false;
        }
        true
    }

    /// The whole tree (`whole_ready`), compacted; waited for. The parts go, so nothing traces them any more: the caller has
    /// waited for the frames that did.
    pub fn into_whole(mut self, ctx: &VkContext) -> Option<Blas> {
        let made = self.whole.take().map(|w| {
            let mut size = [0u64; 1];
            let read = unsafe { ctx.device.get_query_pool_results(w.size, 0, &mut size, vk::QueryResultFlags::TYPE_64) };
            w.scratch.destroy(ctx);
            unsafe { ctx.device.destroy_query_pool(w.size, None) };
            if read.is_err() || size[0] == 0 || size[0] >= w.blas.buffer.size {
                return w.blas;
            }
            let Ok(small) = Blas::unbuilt(ctx, size[0]) else { return w.blas };
            let copied = ctx.submit_one_shot(|cmd| unsafe {
                let info = vk::CopyAccelerationStructureInfoKHR::default()
                    .src(w.blas.handle)
                    .dst(small.handle)
                    .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                ctx.accel_struct.cmd_copy_acceleration_structure(cmd, &info);
            });
            let (keep, go) = if copied.is_ok() { (small, w.blas) } else { (w.blas, small) };
            go.destroy(ctx);
            keep
        });
        self.destroy(ctx);
        made
    }

    pub fn held_bytes(&self) -> u64 {
        self.buffer.size + self.scratch.size + self.whole.as_ref().map_or(0, |w| w.blas.buffer.size + w.scratch.size)
    }

    /// Nothing on the queue reads or writes it any more.
    pub fn destroy(self, ctx: &VkContext) {
        if let Some(w) = self.whole {
            w.destroy(ctx);
        }
        for p in self.parts {
            unsafe { ctx.accel_struct.destroy_acceleration_structure(p.handle, None) };
        }
        self.buffer.destroy(ctx);
        self.scratch.destroy(ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_are_the_clay_and_a_run_is_in_those_it_touches() {
        for tris in [1, PART - 1, PART, PART + 1, 5 * PART + 7] {
            let runs: Runs = cut(tris).collect();
            assert_eq!(runs.iter().map(|r| r.1).sum::<u32>(), tris);
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0) && runs.iter().all(|r| r.1 > 0 && r.1 <= PART));
            for run in [(0, 1), (tris - 1, 1), (tris / 2, tris - tris / 2), (0, tris), (tris / 3, 0)] {
                let hit: Vec<usize> =
                    (0..runs.len()).filter(|&k| run.1 > 0 && runs[k].0 < run.0 + run.1 && run.0 < runs[k].0 + runs[k].1).collect();
                assert_eq!(parts_of(run).collect::<Vec<_>>(), hit, "{run:?} of {tris}");
            }
        }
    }
}
