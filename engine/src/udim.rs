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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_follow_maris_numbering() {
        assert_eq!(udim_tile(0.25, 0.5), Some((1001, 0.25, 0.5)));
        assert_eq!(udim_tile(1.5, 0.5), Some((1002, 0.5, 0.5)));
        assert_eq!(udim_tile(9.5, 0.0), Some((1010, 0.5, 0.0)));
        assert_eq!(udim_tile(0.5, 1.25), Some((1011, 0.5, 0.25)));
        assert_eq!(udim_tile(3.0, 2.0), Some((1024, 0.0, 0.0)));
        assert_eq!(udim_tile(9.99, 9.99).map(|t| t.0), Some(1100));
        assert_eq!(udim_tile(-0.1, 0.5), None);
        assert_eq!(udim_tile(10.0, 0.5), None);
        assert_eq!(udim_tile(0.5, 10.0), None);
        assert_eq!(udim_tile(f32::NAN, 0.5), None);
    }

    #[test]
    fn the_table_finds_every_tile_and_falls_back_to_the_first() {
        // three tiles authored (1002, 1001, 1012) and one outside Luna's range (1200: left out)
        let table = udim_table(&[(1002, 7), (1001, 3), (1012, 9), (1200, 11)]);
        assert_eq!(table.len(), UDIM_TABLE_FLOATS);
        assert_eq!(table[0], 3.0);
        assert_eq!(table[1].to_bits(), 3, "the fallback is the lowest tile's texture");
        assert_eq!(udim_lookup(&table, 0.5, 0.5), (3, 0.5, 0.5));
        assert_eq!(udim_lookup(&table, 1.25, 0.75), (7, 0.25, 0.75));
        assert_eq!(udim_lookup(&table, 1.5, 1.5), (9, 0.5, 0.5));
        // a tile with no file (1003) and a UV outside the grid sample the fallback at the UV as given
        assert_eq!(udim_lookup(&table, 2.5, 0.5), (3, 2.5, 0.5));
        assert_eq!(udim_lookup(&table, -0.5, 0.5), (3, -0.5, 0.5));
        let empty = udim_table(&[]);
        assert_eq!(empty[0], 0.0);
        assert_eq!(udim_lookup(&empty, 0.5, 0.5).0, TEX_NONE);
    }

    /// The shader reads the same layout: the header's fallback in .y, then row 1 + tile / 4, lane tile & 3.
    #[test]
    fn the_shader_reads_this_layout() {
        // one lookup (common.slang udimTableLookup) for the image node and the material slots
        let common = include_str!("../shaders/common.slang");
        assert!(common.contains("uint texId = asuint(gSvmData[off].y);"));
        assert!(common.contains("uint tile = uint(ty * 10 + tx);"));
        assert!(common.contains("float4 row = gSvmData[off + 1u + tile / 4u];"));
        assert!(include_str!("../shaders/svm.slang").contains("texId = udimTableLookup(dataOff, uv, sampUv);"));
        let table = udim_table(&[(1001, 1), (1006, 6)]);
        // tile 1006 = index 5: row 1 + 5 / 4 = 2, lane 5 & 3 = 1
        assert_eq!(table[2 * 4 + 1].to_bits(), 6);
        // the C ABI's size is this table's
        let ffi = include_str!("../../hydra/rostrum_rt_ffi.h");
        assert!(ffi.contains(&format!("RT_UDIM_TABLE_FLOATS = {UDIM_TABLE_FLOATS};")));
    }
}
