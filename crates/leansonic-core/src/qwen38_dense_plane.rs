//! Native or losslessly stored Q8 dense projection planes.
use crate::safetensors::TensorView;
use std::borrow::Cow;

#[derive(Clone, Copy)]
pub(super) enum Plane {
    Codes,
    Scales,
}

impl Plane {
    pub(super) fn read<'a>(
        self,
        tensor: TensorView<'a>,
        rows: usize,
        cols: usize,
    ) -> Result<Cow<'a, [u8]>, String> {
        let (dtype, width) = match self {
            Self::Codes => ("I8", 1),
            Self::Scales => ("BF16", 2),
        };
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(width))
            .ok_or("Q8 plane too large")?;
        if tensor.dtype == dtype && tensor.shape == [rows, cols] && tensor.data.len() == bytes {
            return Ok(Cow::Borrowed(tensor.data));
        }
        if tensor.dtype != "U8" || tensor.shape != [tensor.data.len()] {
            return Err(format!("invalid {dtype} Q8 plane for {rows}x{cols}"));
        }
        #[cfg(not(feature = "q38-zstd-weights"))]
        return Err("compressed Q8 planes require q38-zstd-weights".into());
        #[cfg(feature = "q38-zstd-weights")]
        self.unpack(tensor.data, rows, cols, bytes).map(Cow::Owned)
    }

    #[cfg(feature = "q38-zstd-weights")]
    fn unpack(self, data: &[u8], rows: usize, cols: usize, size: usize) -> Result<Vec<u8>, String> {
        let tag = match self {
            Self::Codes => b"Q8ZC0001",
            Self::Scales => b"Q8ZS0001",
        };
        if data.len() < 20 || data[..8] != tag[..] || !data.len().is_multiple_of(8) {
            return Err("invalid compressed Q8 header".into());
        }
        let number = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let end = 20usize
            .checked_add(number(16))
            .ok_or("Q8 frame too large")?;
        if number(8) != rows
            || number(12) != cols
            || !(25..=data.len()).contains(&end)
            || data.len() - end >= 8
            || data[end..].iter().any(|&b| b != 0)
        {
            return Err("invalid compressed Q8 shape, length or padding".into());
        }
        let frame = &data[20..end];
        if frame[..4] != [0x28, 0xb5, 0x2f, 0xfd] || frame[4] & 4 == 0 {
            return Err("expected a checksummed Zstandard Q8 frame".into());
        }
        let mut decoded = vec![0; size];
        if !super::expert_weight::decompress_zstd(frame, &mut decoded) {
            return Err("invalid compressed Q8 data".into());
        }
        match self {
            Self::Codes => Ok(decoded),
            Self::Scales => {
                let (lo, hi) = decoded.split_at(size / 2);
                let mut output = Vec::with_capacity(size);
                for (&low, &high) in lo.iter().zip(hi) {
                    output.extend_from_slice(&[low, high]);
                }
                Ok(output)
            }
        }
    }
}

#[cfg(all(test, feature = "q38-zstd-weights"))]
mod tests {
    use super::*;

    // Standard checksummed Zstd frame for the 16 bytes 0..15.
    const FRAME: &[u8] = &[
        0x28, 0xb5, 0x2f, 0xfd, 0x24, 0x10, 0x81, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 0xf7, 0x69, 0x41, 0xb8,
    ];

    fn packed(tag: &[u8; 8], cols: u32) -> Vec<u8> {
        let mut buf = tag.to_vec();
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&cols.to_le_bytes());
        buf.extend_from_slice(&(FRAME.len() as u32).to_le_bytes());
        buf.extend_from_slice(FRAME);
        buf.resize(buf.len().next_multiple_of(8), 0);
        buf
    }

    #[test]
    fn codes_and_scale_byte_order_round_trip() {
        let codes = packed(b"Q8ZC0001", 16);
        assert_eq!(
            Plane::Codes.unpack(&codes, 1, 16, 16).unwrap(),
            (0..16).collect::<Vec<u8>>()
        );
        let scales = packed(b"Q8ZS0001", 8);
        assert_eq!(
            Plane::Scales.unpack(&scales, 1, 8, 16).unwrap(),
            [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        );
    }

    #[test]
    fn rejects_wrong_plane_shape_checksum_and_padding() {
        let data = packed(b"Q8ZC0001", 16);
        for index in [0, 8, 12, 16, 20, 24, 20 + FRAME.len() - 1, data.len() - 1] {
            let mut corrupt = data.clone();
            corrupt[index] ^= 4;
            assert!(
                Plane::Codes.unpack(&corrupt, 1, 16, 16).is_err(),
                "byte {index}"
            );
        }
        assert!(Plane::Scales.unpack(&data, 1, 16, 32).is_err());
        assert!(Plane::Codes.unpack(&data[..18], 1, 16, 16).is_err());
    }
}
