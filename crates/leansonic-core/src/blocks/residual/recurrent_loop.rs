//! Verified `blocks/residual/recurrent_loop` — Recurrent Weight-Tied Loop Topology (`#1529` Milestone B).
//! Used by `Dory2.0-4B` (`14` Prologue + `24` Loop Body x `K=4` + `14` Epilogue = `124` effective layers).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentLoopSpec {
    pub prologue_layers: usize,
    pub body_layers: usize,
    pub epilogue_layers: usize,
    pub default_loops: usize,
    pub max_loops: usize,
}

impl RecurrentLoopSpec {
    pub const fn dory2() -> Self {
        Self {
            prologue_layers: 14,
            body_layers: 24,
            epilogue_layers: 14,
            default_loops: 4,
            max_loops: 4,
        }
    }

    #[inline]
    pub const fn physical_layers(&self) -> usize {
        self.prologue_layers + self.body_layers + self.epilogue_layers
    }

    #[inline]
    pub const fn effective_layers(&self, num_loops: usize) -> usize {
        self.prologue_layers + self.body_layers * num_loops + self.epilogue_layers
    }

    #[inline]
    pub const fn map_effective_to_physical(&self, eff_layer: usize, num_loops: usize) -> usize {
        let loop_total = self.body_layers * num_loops;
        if eff_layer < self.prologue_layers {
            eff_layer
        } else if eff_layer < self.prologue_layers + loop_total {
            self.prologue_layers + ((eff_layer - self.prologue_layers) % self.body_layers)
        } else {
            self.prologue_layers
                + self.body_layers
                + (eff_layer - (self.prologue_layers + loop_total))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentLoopBlock {
    pub spec: RecurrentLoopSpec,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dory2_recurrent_loop_layer_mapping() {
        let spec = RecurrentLoopSpec::dory2();
        assert_eq!(spec.physical_layers(), 52);
        assert_eq!(spec.effective_layers(4), 124);
        assert_eq!(spec.effective_layers(1), 52);
        assert_eq!(spec.map_effective_to_physical(0, 4), 0);
        assert_eq!(spec.map_effective_to_physical(14, 4), 14);
        assert_eq!(spec.map_effective_to_physical(38, 4), 14); // 2nd loop iter start
        assert_eq!(spec.map_effective_to_physical(110, 4), 38); // epilogue start
        assert_eq!(spec.map_effective_to_physical(123, 4), 51); // last layer
    }
}
