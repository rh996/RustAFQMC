use alm_algebra::{Operator, UdvState, UdvSide, Configuration};
use alm_hamiltonian::Hamiltonian;
use num_complex::Complex64;
use faer::Mat;
use faer::prelude::SpSolver;

pub struct BssSolver {
    pub ltrot: usize,
    pub n_fl: usize,
    pub n_op: usize,
    pub nwrap: usize,
    pub configuration: Configuration,
    pub gr: Vec<Mat<Complex64>>, // One per flavor
    pub udv_st: Vec<Vec<UdvState>>, // [ltrot/nwrap][n_fl]
}

impl BssSolver {
    pub fn new(ltrot: usize, n_fl: usize, n_op: usize, nwrap: usize, ndim: usize) -> Self {
        let mut gr = Vec::with_capacity(n_fl);
        for _ in 0..n_fl {
            gr.push(Mat::zeros(ndim, ndim));
        }

        let nstm = if ltrot % nwrap == 0 { ltrot / nwrap } else { ltrot / nwrap + 1 };
        let mut udv_st = Vec::with_capacity(nstm);
        for _ in 0..nstm {
            let mut fl_st = Vec::with_capacity(n_fl);
            for _ in 0..n_fl {
                fl_st.push(UdvState::new(ndim, ndim, UdvSide::Right, false));
            }
            udv_st.push(fl_st);
        }

        let mut configuration = Configuration::new(n_op, ltrot);
        use rand::Rng;
        let mut rng = rand::thread_rng();
        for t in 0..ltrot {
            for i in 0..n_op {
                configuration.f.write(i, t, if rng.gen_bool(0.5) { 1.0 } else { -1.0 });
            }
        }

        Self {
            ltrot,
            n_fl,
            n_op,
            nwrap,
            configuration,
            gr,
            udv_st,
        }
    }

    pub fn wrap_up_t<H: Hamiltonian>(&mut self, ham: &mut H) {
        for nf in 0..self.n_fl {
            let ops_t = &ham.op_t()[nf];
            for op in ops_t {
                op.apply_left(&mut self.gr[nf], op.g);
                op.apply_right(&mut self.gr[nf], -op.g);
            }
        }
    }

    pub fn wrap_down_t<H: Hamiltonian>(&mut self, ham: &mut H) {
        for nf in 0..self.n_fl {
            let ops_t = &ham.op_t()[nf];
            for op in ops_t.iter().rev() {
                op.apply_left(&mut self.gr[nf], -op.g);
                op.apply_right(&mut self.gr[nf], op.g);
            }
        }
    }

    pub fn sweep<H: Hamiltonian>(&mut self, ham: &mut H) {
        let ndim = self.gr[0].nrows();
        let mut udvr = vec![UdvState::new(ndim, ndim, UdvSide::Right, false); self.n_fl];
        let mut udvl = vec![UdvState::new(ndim, ndim, UdvSide::Right, false); self.n_fl];
        
        // 1. Forward propagation to fill udv_st
        self.propagate_left(ham, &mut udvl);
        
        // 2. Backward sweep with updates
        use rand::Rng;
        let mut rng = rand::thread_rng();

        for nf in 0..self.n_fl {
            udvr[nf].reset(UdvSide::Right, None);
        }

        for ntau in 0..self.ltrot {
            // Update Green function at current ntau
            if ntau % self.nwrap == 0 {
                let step = ntau / self.nwrap;
                Self::compute_gr(&mut self.gr, &udvr, &self.udv_st[step], self.n_fl);
                // Move G to the interaction-at-end position
                self.wrap_up_t(ham);
            }

            // Sequential updates for each operator
            for i in 0..self.n_op {
                let phi_old = self.configuration.f.read(i, ntau);
                let phi_new = -phi_old; // Ising flip
                
                let mut ratio = Complex64::new(ham.s0(i, ntau, Complex64::new(phi_new, 0.0), &self.configuration), 0.0);
                
                let mut deltas = Vec::with_capacity(self.n_fl);
                for nf in 0..self.n_fl {
                    let op = &ham.op_v()[nf][i];
                    let g = op.g;
                    let delta = (g * (phi_new - phi_old)).exp() - 1.0;
                    deltas.push(delta);
                    
                    let p_idx = op.p[0];
                    let det_ratio = 1.0 + delta * (1.0 - self.gr[nf].read(p_idx, p_idx));
                    ratio *= det_ratio;
                }
                
                if rng.gen::<f64>() < ratio.norm() {
                    self.configuration.f.write(i, ntau, phi_new);
                    
                    for nf in 0..self.n_fl {
                        let op = &ham.op_v()[nf][i];
                        let delta = deltas[nf];
                        let p_idx = op.p[0];
                        
                        let denom = 1.0 + delta * (1.0 - self.gr[nf].read(p_idx, p_idx));
                        let factor = delta / denom;
                        
                        let gr_col_i = self.gr[nf].col(p_idx).to_owned();
                        let mut gr_row_i = self.gr[nf].row(p_idx).to_owned();
                        let val_ii = gr_row_i.read(p_idx);
                        gr_row_i.write(p_idx, val_ii - 1.0);
                        
                        for k in 0..ndim {
                            let val_k = gr_row_i.read(k);
                            for j in 0..ndim {
                                let update = factor * gr_col_i.read(j) * val_k;
                                let old_val = self.gr[nf].read(j, k);
                                self.gr[nf].write(j, k, old_val + update);
                            }
                        }
                    }
                }
            }

            // Wrap through B_v (new) and B_t to move to ntau + 1
            for nf in 0..self.n_fl {
                let ops_v = &ham.op_v()[nf];
                for (i, op) in ops_v.iter().enumerate() {
                    let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                    op.apply_left(&mut self.gr[nf], op.g * phi);
                    op.apply_right(&mut self.gr[nf], -op.g * phi);
                }
            }
            self.wrap_up_t(ham);
            
            // Also propagate udvr
            for nf in 0..self.n_fl {
                let ops_v = &ham.op_v()[nf];
                let ops_t = &ham.op_t()[nf];
                
                for op in ops_t {
                    op.apply_left(&mut udvr[nf].u, op.g);
                }
                for (i, op) in ops_v.iter().enumerate() {
                    let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                    op.apply_left(&mut udvr[nf].u, op.g * phi);
                }
            }
            
            let ntau1 = ntau + 1;
            if ntau1 % self.nwrap == 0 && ntau1 < self.ltrot {
                let eye = Mat::<Complex64>::identity(ndim, ndim);
                for nf in 0..self.n_fl {
                    udvr[nf].decompose(&eye);
                }
            }
        }
    }

    pub fn wrap_up<H: Hamiltonian>(&mut self, ham: &mut H, ntau: usize) {
        for nf in 0..self.n_fl {
            let ops_v = &ham.op_v()[nf];
            let ops_t = &ham.op_t()[nf];
            
            // G(tau+1) = B_tau G(tau) B_tau^-1
            // Apply B_tau to the left and B_tau^-1 to the right
            
            // 1. Apply B_v
            for (i, op) in ops_v.iter().enumerate() {
                let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                op.apply_left(&mut self.gr[nf], op.g * phi);
                op.apply_right(&mut self.gr[nf], -op.g * phi);
            }

            // 2. Apply B_t
            for op in ops_t {
                op.apply_left(&mut self.gr[nf], op.g);
                op.apply_right(&mut self.gr[nf], -op.g);
            }
        }
    }

    pub fn wrap_down<H: Hamiltonian>(&mut self, ham: &mut H, ntau: usize) {
        for nf in 0..self.n_fl {
            let ops_v = &ham.op_v()[nf];
            let ops_t = &ham.op_t()[nf];
            
            // G(tau) = B_tau^-1 G(tau+1) B_tau
            
            // 1. Apply B_t^-1
            for op in ops_t.iter().rev() {
                op.apply_left(&mut self.gr[nf], -op.g);
                op.apply_right(&mut self.gr[nf], op.g);
            }

            // 2. Apply B_v^-1
            for (i, op) in ops_v.iter().enumerate().rev() {
                let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                op.apply_left(&mut self.gr[nf], -op.g * phi);
                op.apply_right(&mut self.gr[nf], op.g * phi);
            }
        }
    }

    pub fn propagate_right<H: Hamiltonian>(&mut self, ham: &mut H, udvr: &mut [UdvState]) {
        for ntau in 0..self.ltrot {
            for nf in 0..self.n_fl {
                let ops_v = &ham.op_v()[nf];
                let ops_t = &ham.op_t()[nf];
                
                for op in ops_t {
                    op.apply_left(&mut udvr[nf].u, op.g);
                }
                
                for (i, op) in ops_v.iter().enumerate() {
                    let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                    op.apply_left(&mut udvr[nf].u, op.g * phi);
                }
            }
            
            let ntau1 = ntau + 1;
            if ntau1 % self.nwrap == 0 && ntau1 < self.ltrot {
                for nf in 0..self.n_fl {
                    let eye = Mat::<Complex64>::identity(self.gr[0].nrows(), self.gr[0].nrows());
                    udvr[nf].decompose(&eye);
                }
            }
        }
    }

    pub fn propagate_left<H: Hamiltonian>(&mut self, ham: &mut H, udvl: &mut [UdvState]) {
        for ntau in (0..self.ltrot).rev() {
            for nf in 0..self.n_fl {
                let ops_v = &ham.op_v()[nf];
                let ops_t = &ham.op_t()[nf];
                
                for (i, op) in ops_v.iter().enumerate().rev() {
                    let phi = Complex64::new(self.configuration.f.read(i, ntau), 0.0);
                    op.apply_left(&mut udvl[nf].u, (op.g * phi).conj());
                }
                
                for op in ops_t.iter().rev() {
                    op.apply_left(&mut udvl[nf].u, op.g.conj());
                }
            }
            
            if ntau % self.nwrap == 0 {
                let step = ntau / self.nwrap;
                for nf in 0..self.n_fl {
                    let eye = Mat::<Complex64>::identity(self.gr[0].nrows(), self.gr[0].nrows());
                    udvl[nf].decompose(&eye);
                    self.udv_st[step][nf] = udvl[nf].clone();
                }
            }
        }
    }

    pub fn compute_gr(gr: &mut [Mat<Complex64>], udvr: &[UdvState], udvl: &[UdvState], n_fl: usize) {
        for nf in 0..n_fl {
            let ndim = gr[nf].nrows();
            
            let ur = &udvr[nf].u;
            let dr = udvr[nf].d.as_ref().unwrap();
            let vr = udvr[nf].v.as_ref().unwrap();
            
            let ul = &udvl[nf].u;
            let dl = udvl[nf].d.as_ref().unwrap();
            let vl = udvl[nf].v.as_ref().unwrap();
            
            // Stable Green function computation:
            // G = [I + U_R D_R V_R V_L^H D_L U_L^H]^-1
            // G = U_L D_L^-1 [ (D_R^-1 U_R^H U_L D_L^-1) + V_R V_L^H ]^-1 D_R^-1 U_R^H
            
            // To avoid large numbers, we can use the identity:
            // G = U_L V_L^H [ (D_L V_L^H U_R D_R) + V_L^H U_R V_R^-1 ] ... no.
            
            // Let's use the ALF approach:
            // M = U_R^H U_L + D_R (V_R V_L^H) D_L
            // Divide rows by max(1, D_R) and columns by max(1, D_L)
            let mut m = ur.adjoint() * ul;
            let vrvl = vr * vl.adjoint();
            
            let mut dr_max = Vec::with_capacity(ndim);
            let mut dl_max = Vec::with_capacity(ndim);
            for i in 0..ndim {
                dr_max.push(dr[i].max(1.0));
                dl_max.push(dl[i].max(1.0));
            }

            for j in 0..ndim {
                for i in 0..ndim {
                    let val = m.read(i, j) / (dr_max[i] * dl_max[j]) 
                            + Complex64::from((dr[i]/dr_max[i]) * (dl[j]/dl_max[j])) * vrvl.read(i, j);
                    m.write(i, j, val);
                }
            }
            
            let lu = m.full_piv_lu();
            
            // Solve M X = (U_R^H / D_R_max)
            let mut rhs = ur.adjoint().to_owned();
            for i in 0..ndim {
                for j in 0..ndim {
                    let val = rhs.read(i, j);
                    rhs.write(i, j, val / Complex64::from(dr_max[i]));
                }
            }
            
            let x = lu.solve(&rhs);
            
            // G = (U_L / D_L_max) * X
            let mut ul_scaled = ul.clone();
            for j in 0..ndim {
                for i in 0..ndim {
                    let val = ul_scaled.read(i, j);
                    ul_scaled.write(i, j, val / Complex64::from(dl_max[j]));
                }
            }
            
            gr[nf] = ul_scaled * x;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alm_hamiltonian::Hubbard;
    use alm_analysis::ScalarObservable;

    #[test]
    fn test_hubbard_4x4() {
        let lx = 4;
        let ly = 4;
        let t = 1.0;
        let u = 4.0;
        let beta = 2.0;
        let dtau = 0.1;
        let mut ham = Hubbard::new(lx, ly, t, u, beta, dtau);
        
        let n_fl = 2;
        let n_op = ham.n_sites;
        let ltrot = ham.ltrot;
        let nwrap = 10;
        let ndim = ham.n_sites;
        
        let mut solver = BssSolver::new(ltrot, n_fl, n_op, nwrap, ndim);
        
        // 10 warm-up sweeps
        for _ in 0..10 {
            solver.sweep(&mut ham);
        }
        
        // 200 measurement sweeps
        for _ in 0..200 {
            solver.sweep(&mut ham);
            ham.obser(&solver.gr, Complex64::new(1.0, 0.0), 0, 1.0);
            
            // Print density for site 0
            let n_up = 1.0 - solver.gr[0].read(0, 0);
            let n_down = 1.0 - solver.gr[1].read(0, 0);
            println!("n_up: {:?}, n_down: {:?}", n_up.re, n_down.re);
        }
        
        let (mean_e, err_e) = ham.obs_energy.analyze();
        let (mean_d, err_d) = ham.obs_double_occ.analyze();
        println!("Hubbard 4x4 U=4 beta=2: <E> = {:?} +/- {:?}", mean_e.re, err_e.re);
        println!("Hubbard 4x4 U=4 beta=2: <D> = {:?} +/- {:?}", mean_d.re, err_d.re);
    }
}
