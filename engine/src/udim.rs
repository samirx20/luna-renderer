//! UDIM tiles (LUNA-NEXT rank 11): which tile a UV falls in, and the table the shaders read to find its texture.
//!
//! A UDIM image is one file per unit square of UV space: tile 1001 covers u, v in [0, 1), 1002 the square to its
//! right, …, 1010 the tenth, 1011 the square above 1001; Mari's convention, 10 tiles a row:
//!   tile = 1001 + floor(u) + 10 * floor(v),  0 <= floor(u) < 10,  0 <= floor(v).
//! Luna covers tiles 1001..1100 (10 x 10). The table (svm.slang svmSampleImage reads it from gSvmData) is
//! 1 + 25 float4s: (tile count, fallback texture id as bits, 0, 0), then the texture id of every tile 1001..1100 in
//! order, 4 a float4, TEX_NONE where the file is missing (that UV samples the fallback, the first tile found).
//! hydra/renderPass.cpp fills every table through rt_udim_table (SVM image nodes and the material slots'
//! GpuMaterial.udim_tables), so the host and this test share one layout.

use crate::types::TEX_NONE;

/// Tiles Luna covers: 1001..1100.
pub const UDIM_TILES: u32 = 100;
/// float4 rows after the header.
pub const UDIM_TILE_ROWS: u32 = UDIM_TILES / 4;
/// floats in one table (header + rows, 4 floats each).
pub const UDIM_TABLE_FLOATS: usize = (1 + UDIM_TILE_ROWS as usize) * 4;

/// The tile a UV falls in and the UV inside it; None outside 1001..1100 (left of / below the first tile, right of
/// the tenth column, above the tenth row).
pub fn udim_tile(u: f32, v: f32) -> Option<(u32, f32, f32)> {
    if !(u.is_finite() && v.is_finite()) {
        return None;
    }
    let (tx, ty) = (u.floor(), v.floor());
    if !(0.0..10.0).contains(&tx) || !(0.0..10.0).contains(&ty) {
        return None;
    }
    Some((1001 + tx as u32 + 10 * ty as u32, u - tx, v - ty))
}

/// The table for these (tile, texture id) pairs, in any order; tiles outside 1001..1100 are left out. The fallback
/// is the lowest tile's texture (TEX_NONE with no tiles).
pub fn udim_table(tiles: &[(u32, u32)]) -> Vec<f32> {
    let mut t = vec![f32::from_bits(TEX_NONE); UDIM_TABLE_FLOATS];
    let inside: Vec<(u32, u32)> =
        tiles.iter().copied().filter(|&(tile, _)| (1001..1001 + UDIM_TILES).contains(&tile)).collect();
    let fallback = inside.iter().min_by_key(|&&(tile, _)| tile).map_or(TEX_NONE, |&(_, id)| id);
    t[0] = inside.len() as f32;
    t[1] = f32::from_bits(fallback);
    t[2] = 0.0;
    t[3] = 0.0;
    for (tile, id) in inside {
        t[4 + (tile - 1001) as usize] = f32::from_bits(id);
    }
    t
}

/// What a lookup in `table` at (u, v) samples: (texture id, UV inside it) — the tile's own texture with the UV moved
/// into its square, else the fallback at the UV as given (svmSampleImage's rule).
pub fn udim_lookup(table: &[f32], u: f32, v: f32) -> (u32, f32, f32) {
    let fallback = table.get(1).map_or(TEX_NONE, |f| f.to_bits());
    if let Some((tile, lu, lv)) = udim_tile(u, v) {
        if let Some(id) = table.get(4 + (tile - 1001) as usize).map(|f| f.to_bits()) {
            if id != TEX_NONE {
                return (id, lu, lv);
            }
        }
    }
    (fallback, u, v)
}
