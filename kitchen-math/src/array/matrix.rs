//! A row-major `[rows, cols]` matrix on the device whose shape travels with its buffer: checked
//! once when it is made, so operations never take a raw handle and a size that may disagree.

use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use super::{DeviceFloat, buffer, layout};
use crate::error::{MathError, MathResult};
use crate::linalg::MatrixView;

/// `rows × cols` values of `F`, row-major, on the device.
#[derive(Debug, Clone)]
pub struct Matrix<F: DeviceFloat> {
    handle: Handle,
    rows: usize,
    cols: usize,
    _element: PhantomData<F>,
}

impl<F: DeviceFloat> Matrix<F> {
    /// Uploads `data` (`rows · cols` values, row-major).
    pub fn upload(client: &Client, data: &[F], rows: usize, cols: usize) -> MathResult<Self> {
        check_len(data.len(), rows, cols)?;
        Ok(Self::wrap(buffer::upload(client, data), rows, cols))
    }

    /// A matrix whose values are not set (an output to fill).
    pub fn empty(client: &Client, rows: usize, cols: usize) -> Self {
        Self::wrap(buffer::empty::<F>(client, rows * cols), rows, cols)
    }

    /// A matrix of `value`.
    pub fn filled(client: &Client, rows: usize, cols: usize, value: F) -> Self {
        Self::wrap(buffer::filled::<F>(client, rows * cols, value), rows, cols)
    }

    /// A matrix over an existing buffer, which must hold at least `rows · cols` values.
    pub fn from_handle(handle: Handle, rows: usize, cols: usize) -> MathResult<Self> {
        let (have, need) = (handle.size_in_used() as usize, rows * cols * size_of::<F>());
        if have < need {
            return Err(MathError::ShapeMismatch {
                expected: vec![rows, cols],
                actual: vec![have / size_of::<F>().max(1)],
            });
        }
        Ok(Self::wrap(handle, rows, cols))
    }

    fn wrap(handle: Handle, rows: usize, cols: usize) -> Self {
        Self { handle, rows, cols, _element: PhantomData }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// `rows · cols`.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// The buffer (for kernels and the older functions that take handles).
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    pub fn into_handle(self) -> Handle {
        self.handle
    }

    /// The values, row-major (one read from the device).
    pub fn download(&self, client: &Client) -> Vec<F> {
        buffer::download_prefix::<F>(client, self.handle.clone(), self.len())
    }

    /// The same values as `[cols, rows]` (a transpose on the device).
    pub fn transposed(&self, client: &Client) -> Self {
        let out = Self::empty(client, self.cols, self.rows);
        if !self.is_empty() {
            layout::transpose::<F>(client, &self.handle, &out.handle, self.rows, self.cols);
        }
        out
    }

    /// The matrix as a matmul operand.
    pub fn view(&self) -> MatrixView {
        MatrixView::row_major(&self.handle, self.len(), self.rows, self.cols)
    }

    /// An error unless the shape is `[rows, cols]`.
    pub fn expect_shape(&self, rows: usize, cols: usize) -> MathResult<()> {
        if self.shape() == [rows, cols] {
            Ok(())
        } else {
            Err(MathError::ShapeMismatch { expected: vec![rows, cols], actual: self.shape().to_vec() })
        }
    }
}

fn check_len(len: usize, rows: usize, cols: usize) -> MathResult<()> {
    if len == rows * cols {
        Ok(())
    } else {
        Err(MathError::ShapeMismatch { expected: vec![rows, cols], actual: vec![len] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes_are_checked(client: &Client) {
        assert!(Matrix::<f32>::upload(client, &[1.0; 5], 2, 3).is_err());
        let m = Matrix::<f32>::upload(client, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        assert_eq!(m.shape(), [2, 3]);
        assert!(m.expect_shape(3, 2).is_err());
        assert_eq!(m.transposed(client).download(client), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(Matrix::<f32>::from_handle(m.handle().clone(), 4, 4).is_err());
    }
    runtime_test!(test_matrix_shapes, shapes_are_checked);
}
