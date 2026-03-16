use faer::Col;

#[derive(Debug, Clone)]
pub struct Lattice {
    pub n: usize,
    pub a1: Col<f64>,
    pub a2: Col<f64>,
    pub l1: Col<f64>,
    pub l2: Col<f64>,
    pub list: Vec<i32>, // Flattened n x 2
    pub invlist: Vec<i32>, // Flattened l1 x l2
}

impl Lattice {
    pub fn new_square(l1: usize, l2: usize) -> Self {
        let n = l1 * l2;
        Self {
            n,
            a1: Col::zeros(2),
            a2: Col::zeros(2),
            l1: Col::zeros(2),
            l2: Col::zeros(2),
            list: vec![0; n * 2],
            invlist: vec![0; l1 * l2],
        }
    }
}
