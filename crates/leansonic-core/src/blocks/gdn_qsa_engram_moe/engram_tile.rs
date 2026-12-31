//! Four Engram rows share 320 Q4 weight bytes and two 25-byte planes of ten-bit indices.
use super::ShardedSafeTensors;
use crate::blocks::memory::tiered_engram::EngramBytes;
use crate::generated_low_ir::{
    engram_tile_header_valid_1296_ir, engram_tile_index_of_row_1296_ir,
    engram_tile_param_bit_offset_1296_ir, engram_tile_slot_of_row_1296_ir,
};
use crate::generated_spec::{
    ENGRAM_TILE_BYTES_SSOT, ENGRAM_TILE_HEADER_BYTES_SSOT, ENGRAM_TILE_INDEX_MASK_SSOT,
    ENGRAM_TILE_PARAMS_PER_ROW_SSOT, ENGRAM_TILE_PLANE_BYTES_SSOT,
    ENGRAM_TILE_ROW_WEIGHT_BYTES_SSOT, ENGRAM_TILE_WEIGHT_BYTES_SSOT,
};

pub(crate) type EngramRow<'a> = (
    &'a [u8; ENGRAM_TILE_ROW_WEIGHT_BYTES_SSOT],
    [u16; ENGRAM_TILE_PARAMS_PER_ROW_SSOT],
    [u16; ENGRAM_TILE_PARAMS_PER_ROW_SSOT],
);

pub(crate) struct TiledShard {
    pub(crate) bytes: EngramBytes,
    pub(crate) layout: Layout,
}

pub(crate) struct Layout {
    pub(crate) scale_end: usize,
    pub(crate) bias_end: usize,
}

impl Layout {
    pub(crate) fn parse(data: &[u8], expected: usize) -> Result<Self, String> {
        if data.len() < ENGRAM_TILE_HEADER_BYTES_SSOT || &data[..8] != b"Q38TILE4" {
            return Err("invalid Engram tile header".into());
        }
        let rows = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let scales = u16::from_le_bytes(data[12..14].try_into().unwrap()) as usize;
        let biases = u16::from_le_bytes(data[14..16].try_into().unwrap()) as usize;
        let scale_end = ENGRAM_TILE_HEADER_BYTES_SSOT + 2 * scales;
        let bias_end = scale_end + 2 * biases;
        if !engram_tile_header_valid_1296_ir(
            rows as u64,
            expected as u64,
            scales as u64,
            biases as u64,
            data.len() as u64,
        ) {
            return Err("invalid Engram tile dimensions".into());
        }
        Ok(Self {
            scale_end,
            bias_end,
        })
    }

    pub(crate) fn row<'a>(&self, data: &'a [u8], row: usize) -> Result<EngramRow<'a>, String> {
        let tiles = data[self.bias_end..]
            .as_chunks::<ENGRAM_TILE_BYTES_SSOT>()
            .0;
        let tile_idx = engram_tile_index_of_row_1296_ir(row as u64) as usize;
        let tile = tiles.get(tile_idx).ok_or("Engram tile row out of range")?;
        let slot = engram_tile_slot_of_row_1296_ir(row as u64) as usize;
        let weights = tile[..ENGRAM_TILE_WEIGHT_BYTES_SSOT]
            .as_chunks::<ENGRAM_TILE_ROW_WEIGHT_BYTES_SSOT>()
            .0
            .get(slot)
            .unwrap();
        let scale_plane_end = ENGRAM_TILE_WEIGHT_BYTES_SSOT + ENGRAM_TILE_PLANE_BYTES_SSOT;
        let scales = parameters(
            &tile[ENGRAM_TILE_WEIGHT_BYTES_SSOT..scale_plane_end],
            slot,
            &data[ENGRAM_TILE_HEADER_BYTES_SSOT..self.scale_end],
        )?;
        let biases = parameters(
            &tile[scale_plane_end..],
            slot,
            &data[self.scale_end..self.bias_end],
        )?;
        Ok((weights, scales, biases))
    }
}

pub(crate) fn parameters(
    indices: &[u8],
    slot: usize,
    dictionary: &[u8],
) -> Result<[u16; ENGRAM_TILE_PARAMS_PER_ROW_SSOT], String> {
    let mut words = [0; ENGRAM_TILE_PARAMS_PER_ROW_SSOT];
    for (i, word) in words.iter_mut().enumerate() {
        let bit = engram_tile_param_bit_offset_1296_ir(slot as u64, i as u64) as usize;
        let off = bit / 8;
        let pair = u16::from_le_bytes([indices[off], indices[off + 1]]);
        let index = ((pair >> (bit % 8)) & (ENGRAM_TILE_INDEX_MASK_SSOT as u16)) as usize;
        let value = dictionary
            .as_chunks::<2>()
            .0
            .get(index)
            .ok_or("invalid Engram tile dictionary index")?;
        *word = u16::from_le_bytes(*value);
    }
    Ok(words)
}

impl TiledShard {
    pub(crate) fn open(
        st: &ShardedSafeTensors,
        name: &str,
        expected: usize,
    ) -> Result<Self, String> {
        let value = st.get(name).ok_or_else(|| format!("missing {name}"))?;
        if value.dtype != "U8" || value.shape != [value.data.len()] {
            return Err(format!("invalid Engram tile type or shape: {name}"));
        }
        let layout = Layout::parse(value.data, expected)?;
        let range = st
            .tensor_range(name)
            .ok_or_else(|| format!("missing range for {name}"))?;
        Ok(Self {
            bytes: EngramBytes::Mapped(range),
            layout,
        })
    }
    pub(crate) fn bytes<'a>(&'a self, st: &'a ShardedSafeTensors) -> &'a [u8] {
        self.bytes.get(st)
    }
    pub(crate) fn row<'a>(
        &'a self,
        st: &'a ShardedSafeTensors,
        row: usize,
    ) -> Result<EngramRow<'a>, String> {
        self.layout.row(self.bytes(st), row)
    }

    pub(crate) fn gpu_parts<'a>(
        &'a self,
        st: &'a ShardedSafeTensors,
    ) -> (&'a [u8], &'a [u8], usize) {
        let data = self.bytes(st);
        (
            &data[ENGRAM_TILE_HEADER_BYTES_SSOT..self.layout.scale_end],
            &data[self.layout.scale_end..self.layout.bias_end],
            self.layout.bias_end,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_tile_bounds_and_dictionary_codes() {
        let mut data = Vec::from(*b"Q38TILE4");
        data.extend(4u32.to_le_bytes());
        data.extend([1, 0, 1, 0, 23, 0, 45, 0]);
        data.resize(20 + 370, 0);
        data[20 + 3 * 80] = 123;
        let layout = Layout::parse(&data, 4).unwrap();
        let (w, s, b) = layout.row(&data, 3).unwrap();
        assert_eq!(w[0], 123);
        assert_eq!(s, [23; 5]);
        assert_eq!(b, [45; 5]);
        assert!(layout.row(&data, 4).is_err());
        data[20 + 369] = 255;
        assert!(layout.row(&data, 3).is_err());
        assert!(Layout::parse(&data[..data.len() - 1], 4).is_err());
        assert!(Layout::parse(&data, 8).is_err());
    }

    #[test]
    fn red_green_1296_engram_tile_ssot_boundaries() {
        assert!(engram_tile_header_valid_1296_ir(4, 4, 1, 1, 20 + 370));
        assert!(!engram_tile_header_valid_1296_ir(0, 0, 1, 1, 20));
        assert!(!engram_tile_header_valid_1296_ir(5, 5, 1, 1, 20 + 370));
        assert!(!engram_tile_header_valid_1296_ir(4, 4, 0, 1, 18 + 370));
        assert!(!engram_tile_header_valid_1296_ir(
            4,
            4,
            1025,
            1,
            16 + 2 * 1026 + 370
        ));
        for row in 0..16u64 {
            assert_eq!(
                engram_tile_index_of_row_1296_ir(row) * 4 + engram_tile_slot_of_row_1296_ir(row),
                row
            );
        }
        for slot in 0..4u64 {
            for idx in 0..5u64 {
                let bit = engram_tile_param_bit_offset_1296_ir(slot, idx);
                assert!(bit / 8 + 1 < ENGRAM_TILE_PLANE_BYTES_SSOT as u64);
            }
        }
    }
}
