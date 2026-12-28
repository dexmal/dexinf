use anyhow::{Context, ensure};
use half::f16;
use image::RgbImage;
use rayon::prelude::*;
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

pub const IMAGE_SIZE: u32 = 448;
pub const IMAGE_ELEMENTS: usize = 3 * IMAGE_SIZE as usize * IMAGE_SIZE as usize;

#[derive(Debug, Clone)]
pub struct ImageTensor {
    pub shape: [usize; 3],
    pub values: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ImagePreprocessTimings {
    pub decode: Duration,
    pub pad: Duration,
    pub resize_normalize: Duration,
}

pub fn preprocess_image(encoded: &[u8]) -> anyhow::Result<ImageTensor> {
    let mut values = vec![0.0_f32; IMAGE_ELEMENTS];
    preprocess_image_into(encoded, &mut values)?;
    Ok(ImageTensor {
        shape: [3, IMAGE_SIZE as usize, IMAGE_SIZE as usize],
        values,
    })
}

pub fn preprocess_image_into(encoded: &[u8], output: &mut [f32]) -> anyhow::Result<()> {
    preprocess_image_into_profiled(encoded, output)?;
    Ok(())
}

pub fn preprocess_image_into_profiled(
    encoded: &[u8],
    output: &mut [f32],
) -> anyhow::Result<ImagePreprocessTimings> {
    preprocess_image_into_profiled_with(encoded, output, |value| value as f32 / 127.5 - 1.0)
}

pub fn preprocess_image_fp16_into_profiled(
    encoded: &[u8],
    output: &mut [u16],
) -> anyhow::Result<ImagePreprocessTimings> {
    let table = normalized_fp16_table();
    preprocess_image_into_profiled_with(encoded, output, |value| table[value as usize])
}

fn preprocess_image_into_profiled_with<T, F>(
    encoded: &[u8],
    output: &mut [T],
    normalize: F,
) -> anyhow::Result<ImagePreprocessTimings>
where
    T: Send,
    F: Fn(u8) -> T + Sync,
{
    ensure!(
        output.len() == IMAGE_ELEMENTS,
        "image output must contain {IMAGE_ELEMENTS} values, got {}",
        output.len()
    );
    let decode_start = Instant::now();
    let source = image::load_from_memory(encoded)
        .context("uploaded image cannot be decoded")?
        .into_rgb8();
    let decode = decode_start.elapsed();
    let pad_start = Instant::now();
    let square = pad_to_square(&source);
    let pad = pad_start.elapsed();
    let resize_start = Instant::now();
    resize_inter_linear_u8_to_chw(&square, IMAGE_SIZE, IMAGE_SIZE, output, normalize);
    Ok(ImagePreprocessTimings {
        decode,
        pad,
        resize_normalize: resize_start.elapsed(),
    })
}

fn normalized_fp16_table() -> &'static [u16; 256] {
    static TABLE: OnceLock<[u16; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|value| f16::from_f32(value as f32 / 127.5 - 1.0).to_bits())
    })
}

fn pad_to_square(source: &RgbImage) -> RgbImage {
    let width = source.width() as usize;
    let height = source.height() as usize;
    let side = width.max(height);
    let left = (side - width) / 2;
    let top = (side - height) / 2;
    let row_bytes = width * 3;
    let destination_stride = side * 3;
    let source_values = source.as_raw();
    let mut square = vec![0_u8; side * destination_stride];
    for row in 0..height {
        let source_start = row * row_bytes;
        let destination_start = (top + row) * destination_stride + left * 3;
        square[destination_start..destination_start + row_bytes]
            .copy_from_slice(&source_values[source_start..source_start + row_bytes]);
    }
    RgbImage::from_raw(side as u32, side as u32, square).expect("pre-sized square RGB image")
}

const INTER_RESIZE_COEF_BITS: i32 = 11;
const INTER_RESIZE_COEF_SCALE: i32 = 1 << INTER_RESIZE_COEF_BITS;

#[derive(Debug, Clone, Copy)]
struct LinearAxis {
    lower: usize,
    upper: usize,
    lower_weight: i32,
    upper_weight: i32,
}

fn resize_inter_linear_u8_to_chw<T, F>(
    source: &RgbImage,
    width: u32,
    height: u32,
    output: &mut [T],
    normalize: F,
) where
    T: Send,
    F: Fn(u8) -> T + Sync,
{
    let x_axis = linear_axis(source.width() as usize, width as usize);
    let y_axis = linear_axis(source.height() as usize, height as usize);
    let source_width = source.width() as usize;
    let source_values = source.as_raw();
    let plane = width as usize * height as usize;

    output
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(channel, output_plane)| {
            for (y, y_sample) in y_axis.iter().enumerate() {
                for (x, x_sample) in x_axis.iter().enumerate() {
                    let offset = y * width as usize + x;
                    let top_left = source_values
                        [(y_sample.lower * source_width + x_sample.lower) * 3 + channel];
                    let top_right = source_values
                        [(y_sample.lower * source_width + x_sample.upper) * 3 + channel];
                    let bottom_left = source_values
                        [(y_sample.upper * source_width + x_sample.lower) * 3 + channel];
                    let bottom_right = source_values
                        [(y_sample.upper * source_width + x_sample.upper) * 3 + channel];

                    let horizontal_top = i32::from(top_left) * x_sample.lower_weight
                        + i32::from(top_right) * x_sample.upper_weight;
                    let horizontal_bottom = i32::from(bottom_left) * x_sample.lower_weight
                        + i32::from(bottom_right) * x_sample.upper_weight;

                    // This is OpenCV 4.11's SIMD/scalar 8-bit INTER_LINEAR vertical
                    // path, including its intermediate truncation and final rounding.
                    let top = (y_sample.lower_weight * (horizontal_top >> 4)) >> 16;
                    let bottom = (y_sample.upper_weight * (horizontal_bottom >> 4)) >> 16;
                    let value = ((top + bottom + 2) >> 2).clamp(0, 255) as u8;
                    output_plane[offset] = normalize(value);
                }
            }
        });
}

fn linear_axis(source: usize, destination: usize) -> Vec<LinearAxis> {
    let scale = source as f64 / destination as f64;
    (0..destination)
        .map(|output| {
            let coordinate = (((output as f64 + 0.5) * scale) - 0.5) as f32;
            let mut lower = coordinate.floor() as isize;
            let mut fraction = coordinate - lower as f32;
            if lower < 0 {
                lower = 0;
                fraction = 0.0;
            } else if lower >= source as isize - 1 {
                lower = source as isize - 1;
                fraction = 0.0;
            }
            let lower_weight =
                ((1.0 - fraction) * INTER_RESIZE_COEF_SCALE as f32).round_ties_even() as i32;
            let upper_weight = (fraction * INTER_RESIZE_COEF_SCALE as f32).round_ties_even() as i32;
            let lower = lower as usize;
            LinearAxis {
                lower,
                upper: (lower + 1).min(source - 1),
                lower_weight,
                upper_weight,
            }
        })
        .collect()
}
