use alm_algebra::{Operator, OperatorType, Lattice, Configuration};
use crate::Hamiltonian;
use faer::Mat;
use num_complex::Complex64;

pub struct Z2Matter {
    pub lattice: Lattice,
    pub n_sites: usize,
    pub t: f64,
    pub t_z2: f64,
    pub k_gauge: f64,
    pub g_gauge: f64,
    pub h_matter: f64,
    pub beta: f64,
    pub dtau: f64,
    pub ltrot: usize,
    pub op_v: Vec<Vec<Operator>>,
    pub op_t: Vec<Vec<Operator>>,
}

impl Z2Matter {
    pub fn new(lx: usize, ly: usize, t: f64, t_z2: f64, k_gauge: f64, g_gauge: f64, h_matter: f64, beta: f64, dtau: f64) -> Self {
        let n_sites = lx * ly;
        let ltrot = (beta / dtau).round() as usize;
        let lattice = Lattice::new_square(lx, ly);
        
        let mut model = Self {
            lattice,
            n_sites,
            t,
            t_z2,
            k_gauge,
            g_gauge,
            h_matter,
            beta,
            dtau,
            ltrot,
            op_v: vec![Vec::new(); 1],
            op_t: vec![Vec::new(); 1],
        };
        
        model.init();
        model
    }
}

impl Hamiltonian for Z2Matter {
    fn init(&mut self) {
        let lx = (self.n_sites as f64).sqrt() as usize;
        let ly = lx;
        
        // 1. Hopping (fermions)
        // In Z2 matter model, the fermion hopping is coupled to gauge fields.
        // H_f = -t sum_{<ij>} (c_i^dag tau_ij c_j + H.c.)
        // This is handled by Op_V where operators are time-dependent.
        // Op_T here is the bare part (if any).
        self.op_t[0] = Vec::new();

        // 2. Interaction / Coupled hopping
        let mut ops_v = Vec::new();
        
        // Gauge fields on bonds
        for y in 0..ly {
            for x in 0..lx {
                let i = y * lx + x;
                // Horizontal bond
                let ix = y * lx + (x + 1) % lx;
                let mut op = Operator::new(2, OperatorType::DiscreteHS);
                op.p = vec![i, ix];
                op.o.write(0, 1, Complex64::new(1.0, 0.0));
                op.o.write(1, 0, Complex64::new(1.0, 0.0));
                op.set();
                op.g = Complex64::new(self.t_z2, 0.0); // Simplified decoupling
                ops_v.push(op);

                // Vertical bond
                let iy = ((y + 1) % ly) * lx + x;
                let mut op = Operator::new(2, OperatorType::DiscreteHS);
                op.p = vec![i, iy];
                op.o.write(0, 1, Complex64::new(1.0, 0.0));
                op.o.write(1, 0, Complex64::new(1.0, 0.0));
                op.set();
                op.g = Complex64::new(self.t_z2, 0.0);
                ops_v.push(op);
            }
        }
        self.op_v[0] = ops_v;
    }

    fn op_v(&self) -> &[Vec<Operator>] {
        &self.op_v
    }

    fn op_t(&self) -> &[Vec<Operator>] {
        &self.op_t
    }

    fn s0(&self, n: usize, nt: usize, hs_new: Complex64, config: &Configuration) -> f64 {
        // Z2 Gauge action terms: X-term and Flux-term
        // This is complex to implement fully here without FieldList.
        // Returning 1.0 for now as a placeholder.
        1.0
    }

    fn obser(&mut self, _gr: &[Mat<Complex64>], _phase: Complex64, _ntau: usize, _weight: f64) {
    }

    fn obsert(&mut self, _nt: usize, _gt0: &[Mat<Complex64>], _g0t: &[Mat<Complex64>], _g00: &[Mat<Complex64>], _gtt: &[Mat<Complex64>], _phase: Complex64, _weight: f64) {
    }

    fn weight_reconstruction(&self, _weight: &mut [Complex64]) {
    }

    fn gr_reconstruction(&self, _gr: &mut Mat<Complex64>) {
    }
}
