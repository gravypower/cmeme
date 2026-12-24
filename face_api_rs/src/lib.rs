//! CMeme face swap API: detect → assign → swap → restore → upscale → label.

pub mod api;
pub mod cascade;
pub mod detection;
pub mod error;
pub mod geometry;
pub mod img;
pub mod label;
pub mod pipeline;
pub mod processors;
pub mod registry;
