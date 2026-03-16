use faer::{Mat, Col};
use num_complex::Complex64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UdvSide {
    Left,
    Right,
}

#[derive(Debug, Clone)]
pub struct UdvState {
    pub u: Mat<Complex64>,
    pub v: Option<Mat<Complex64>>,
    pub d: Option<Col<f64>>, // We use real D as scales are positive
    pub l: Option<Col<f64>>,
    pub ndim: usize,
    pub n_part: usize,
    pub side: UdvSide,
}

impl UdvState {
    pub fn new(ndim: usize, n_part: usize, side: UdvSide, use_log: bool) -> Self {
        let mut res = Self {
            u: Mat::identity(ndim, n_part),
            v: if side == UdvSide::Right {
                Some(Mat::identity(n_part, n_part))
            } else {
                None
            },
            d: if use_log {
                None
            } else {
                Some(Col::full(n_part, 1.0))
            },
            l: if use_log {
                Some(Col::zeros(n_part))
            } else {
                None
            },
            ndim,
            n_part,
            side,
        };
        res.reset(side, None);
        res
    }

    pub fn reset(&mut self, side: UdvSide, p: Option<&Mat<Complex64>>) {
        self.side = side;
        if let Some(p_mat) = p {
            self.u = p_mat.clone();
        } else {
            self.u = Mat::identity(self.ndim, self.n_part);
        }
        
        if let Some(v) = &mut self.v {
            *v = Mat::identity(self.n_part, self.n_part);
        }
        
        if let Some(d) = &mut self.d {
            *d = Col::full(self.n_part, 1.0);
        }
        
        if let Some(l) = &mut self.l {
            *l = Col::zeros(self.n_part);
        }
    }

    /// Performs UDV decomposition of matrix A * U * D
    pub fn decompose(&mut self, a: &Mat<Complex64>) {
        let mut tmp = a * &self.u;
        
        // Multiply by D
        if let Some(d) = &self.d {
            for j in 0..self.n_part {
                for i in 0..self.ndim {
                    tmp.write(i, j, tmp.read(i, j) * d[j]);
                }
            }
        } else if let Some(l) = &self.l {
            for j in 0..self.n_part {
                let scale = l[j].exp();
                for i in 0..self.ndim {
                    tmp.write(i, j, tmp.read(i, j) * scale);
                }
            }
        }

        // QR decomposition with column pivoting in faer 0.19
        let qr = tmp.col_piv_qr();
        
        // Update U (Q matrix)
        self.u = qr.compute_q();
        
        // Extract R and P
        let r = qr.compute_r();
        let p = qr.col_permutation();
        let (p_indices, _) = p.arrays();

        // Update D and V
        // A = U * D * V
        // From A * U_old * D_old = Q * R * P^T
        // We want new U, D, V such that U * D * V = Q * R * P^T * V_old
        // So U_new = Q
        // D_new = diag(|R_ii|)
        // V_new = (D_new^-1 * R) * P^T * V_old
        
        let mut new_d = Col::zeros(self.n_part);
        for i in 0..self.n_part {
            new_d[i] = r.read(i, i).norm();
        }

        if let Some(v_old) = &mut self.v {
            let mut normalized_r = Mat::zeros(self.n_part, self.n_part);
            for j in 0..self.n_part {
                for i in 0..=j {
                    let d_val = new_d[i];
                    if d_val > 1e-16 {
                        normalized_r.write(i, j, r.read(i, j) / d_val);
                    } else if i == j {
                        normalized_r.write(i, j, Complex64::new(1.0, 0.0));
                    }
                }
            }

            // Apply P^T to columns: (R_norm * P^T)_i,p_j = R_norm_i,j
            let mut r_p = Mat::zeros(self.n_part, self.n_part);
            for j in 0..self.n_part {
                let pj = p_indices[j];
                for i in 0..self.n_part {
                    r_p.write(i, pj, normalized_r.read(i, j));
                }
            }

            *v_old = &r_p * &*v_old;
        }

        if let Some(d_state) = &mut self.d {
            *d_state = new_d;
        } else if let Some(l_state) = &mut self.l {
            for i in 0..self.n_part {
                l_state[i] = new_d[i].ln();
            }
        }
    }
}
