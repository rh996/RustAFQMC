use faer::{Mat, Col, Side};
use num_complex::Complex64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorType {
    Ising = 1,
    DiscreteHS = 2,
    ContinuousScalarHS = 3,
    ComplexThreeBody = 4,
}

#[derive(Debug, Clone)]
pub struct Operator {
    pub n: usize,
    pub n_non_zero: usize,
    pub diag: bool,
    pub o: Mat<Complex64>,
    pub u: Mat<Complex64>,
    pub e: Col<f64>,
    pub p: Vec<usize>,
    pub g: Complex64,
    pub g_t: Option<Vec<Complex64>>,
    pub alpha: Complex64,
    pub op_type: OperatorType,
    pub flip_protocol: i32,
}

impl Operator {
    pub fn new(n: usize, op_type: OperatorType) -> Self {
        Self {
            n,
            n_non_zero: n,
            diag: false,
            o: Mat::zeros(n, n),
            u: Mat::zeros(n, n),
            e: Col::zeros(n),
            p: (0..n).collect(),
            g: Complex64::new(0.0, 0.0),
            g_t: None,
            alpha: Complex64::new(0.0, 0.0),
            op_type,
            flip_protocol: 1,
        }
    }

    pub fn set(&mut self) {
        if self.n == 0 {
            return;
        }

        // Check if diagonal
        self.diag = true;
        for j in 0..self.n {
            for i in 0..self.n {
                if i != j && self.o.read(i, j).norm_sqr() > 1e-18 {
                    self.diag = false;
                    break;
                }
            }
            if !self.diag {
                break;
            }
        }

        if self.diag {
            for i in 0..self.n {
                self.e[i] = self.o.read(i, i).re;
                self.u.write(i, i, Complex64::new(1.0, 0.0));
            }
            self.n_non_zero = self.n;
        } else {
            // Eigendecomposition for Hermitian matrix
            let eig = self.o.selfadjoint_eigendecomposition(Side::Upper);
            let s = eig.s().column_vector();
            for i in 0..self.n {
                self.e[i] = s.read(i).re;
            }
            self.u = eig.u().to_owned();
            
            // Count non-zero eigenvalues
            let mut nz = 0;
            for i in 0..self.n {
                if self.e[i].abs() > 1e-9 {
                    nz += 1;
                }
            }
            self.n_non_zero = nz;
        }
    }

    pub fn exp(&self, g: Complex64) -> Mat<Complex64> {
        let mut res = Mat::zeros(self.n, self.n);
        if self.diag {
            for i in 0..self.n {
                res.write(i, i, (g * self.e[i]).exp());
            }
        } else {
            let mut exp_e = Mat::zeros(self.n, self.n);
            for i in 0..self.n {
                exp_e.write(i, i, (g * self.e[i]).exp());
            }
            res = &self.u * &exp_e * self.u.adjoint();
        }
        res
    }

    /// Applies Op(exp(g * phi * O)) to the left of matrix mat: mat = exp_o * mat
    /// Only the rows specified by self.p are affected.
    pub fn apply_left(&self, mat: &mut Mat<Complex64>, g: Complex64) {
        if g.norm_sqr() < 1e-24 { return; }
        let exp_o = self.exp(g);
        let mut sub_mat = Mat::zeros(self.n, mat.ncols());
        for j in 0..mat.ncols() {
            for i in 0..self.n {
                sub_mat.write(i, j, mat.read(self.p[i], j));
            }
        }
        let res = exp_o * sub_mat;
        for j in 0..mat.ncols() {
            for i in 0..self.n {
                mat.write(self.p[i], j, res.read(i, j));
            }
        }
    }

    /// Applies Op(exp(g * phi * O)) to the right of matrix mat: mat = mat * exp_o
    /// Only the columns specified by self.p are affected.
    pub fn apply_right(&self, mat: &mut Mat<Complex64>, g: Complex64) {
        if g.norm_sqr() < 1e-24 { return; }
        let exp_o = self.exp(g);
        let mut sub_mat = Mat::zeros(mat.nrows(), self.n);
        for j in 0..self.n {
            for i in 0..mat.nrows() {
                sub_mat.write(i, j, mat.read(i, self.p[j]));
            }
        }
        let res = sub_mat * exp_o;
        for j in 0..self.n {
            for i in 0..mat.nrows() {
                mat.write(i, self.p[j], res.read(i, j));
            }
        }
    }
}
