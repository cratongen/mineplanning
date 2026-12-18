use mineplanning_core::MineplanningError;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveMode {
    TotalSubjectToCutoff,
    NetAboveCutoff,
}

impl ObjectiveMode {
    pub fn parse(text: &str) -> Result<Self, MineplanningError> {
        match text {
            "total_subject_to_cutoff" => Ok(Self::TotalSubjectToCutoff),
            "net_above_cutoff" => Ok(Self::NetAboveCutoff),
            other => Err(MineplanningError::InvalidInput(format!(
                "objective {other:?} is not \"total_subject_to_cutoff\" or \"net_above_cutoff\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TotalSubjectToCutoff => "total_subject_to_cutoff",
            Self::NetAboveCutoff => "net_above_cutoff",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    BelowCutoff,
    NonPositiveValue,
    ProbabilityTargetFailed,
    IncompatibleDomains,
    FilterFailed,
    TrueWidthBelowMin,
    TrueWidthAboveMax,
    DipOutOfRange,
    DipChangeExceeded,
    StrikeChangeExceeded,
    WasteFractionExceeded,
    ExclusionFractionExceeded,
    PillarWidthViolated,
    LostInSelection { winner: u32 },
    EvaluationFailed { detail: String },
}

impl RejectReason {
    pub fn code(&self) -> &'static str {
        match self {
            Self::BelowCutoff => "below_cutoff",
            Self::NonPositiveValue => "non_positive_value",
            Self::ProbabilityTargetFailed => "probability_target_failed",
            Self::IncompatibleDomains => "incompatible_domains",
            Self::FilterFailed => "filter_failed",
            Self::TrueWidthBelowMin => "true_width_below_min",
            Self::TrueWidthAboveMax => "true_width_above_max",
            Self::DipOutOfRange => "dip_out_of_range",
            Self::DipChangeExceeded => "dip_change_exceeded",
            Self::StrikeChangeExceeded => "strike_change_exceeded",
            Self::WasteFractionExceeded => "waste_fraction_exceeded",
            Self::ExclusionFractionExceeded => "exclusion_fraction_exceeded",
            Self::PillarWidthViolated => "pillar_width_violated",
            Self::LostInSelection { .. } => "lost_in_selection",
            Self::EvaluationFailed { .. } => "evaluation_failed",
        }
    }
}

/// Geometric, dilution, and cut-off rules for stope candidate generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeRules {
    pub length_m: (f64, f64),
    pub true_width_m: (f64, f64),
    /// `(footwall, hangingwall, roof, floor)` dilution skin thicknesses in metres.
    pub skins_m: (f64, f64, f64, f64),
    pub cutoff_grade: f64,
    pub grade_attr: String,
    pub wall_step_cells: u32,
    pub objective: ObjectiveMode,
    pub max_waste_fraction: Option<f64>,
    pub allowed_domains: Option<Vec<i32>>,
    /// Largest change in framework dip between adjacent sections of a stope, in degrees.
    #[serde(default)]
    pub max_dip_change_deg: Option<f64>,
    /// Largest change in framework strike between adjacent sections of a stope, in degrees.
    #[serde(default)]
    pub max_strike_change_deg: Option<f64>,
    /// Largest fraction of the diluted volume that may lie in excluded blocks.
    #[serde(default)]
    pub max_exclusion_fraction: Option<f64>,
    /// Fixed development cost of one stope (access, slot raise), in currency, deducted once
    /// from the value of every candidate. Set with [`StopeRules::with_stope_development_cost`].
    #[serde(default)]
    pub stope_development_cost: f64,
}

impl StopeRules {
    pub fn new(
        length_m: (f64, f64),
        true_width_m: (f64, f64),
        skins_m: (f64, f64, f64, f64),
        cutoff_grade: f64,
        grade_attr: String,
        wall_step_cells: u32,
        objective: ObjectiveMode,
        max_waste_fraction: Option<f64>,
        allowed_domains: Option<Vec<i32>>,
        max_dip_change_deg: Option<f64>,
        max_strike_change_deg: Option<f64>,
        max_exclusion_fraction: Option<f64>,
    ) -> Result<Self, MineplanningError> {
        if !(length_m.0.is_finite()
            && length_m.1.is_finite()
            && length_m.0 > 0.0
            && length_m.1 >= length_m.0)
        {
            return Err(MineplanningError::InvalidInput(format!(
                "length_m must have 0 < min <= max; got {length_m:?}"
            )));
        }
        if !(true_width_m.0.is_finite()
            && true_width_m.1.is_finite()
            && true_width_m.0 > 0.0
            && true_width_m.1 >= true_width_m.0)
        {
            return Err(MineplanningError::InvalidInput(format!(
                "true_width_m must have 0 < min <= max; got {true_width_m:?}"
            )));
        }
        for (name, val) in [
            ("footwall skin", skins_m.0),
            ("hangingwall skin", skins_m.1),
            ("roof skin", skins_m.2),
            ("floor skin", skins_m.3),
        ] {
            if !(val.is_finite() && val >= 0.0) {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be finite and >= 0; got {val}"
                )));
            }
        }
        if !(cutoff_grade.is_finite() && cutoff_grade >= 0.0) {
            return Err(MineplanningError::InvalidInput(
                "cutoff_grade must be finite and >= 0".into(),
            ));
        }
        if grade_attr.is_empty() {
            return Err(MineplanningError::InvalidInput(
                "grade_attr cannot be empty".into(),
            ));
        }
        if let Some(wf) = max_waste_fraction
            && !(wf.is_finite() && (0.0..=1.0).contains(&wf))
        {
            return Err(MineplanningError::InvalidInput(format!(
                "max_waste_fraction must be in [0, 1]; got {wf}"
            )));
        }
        if let Some(ref domains) = allowed_domains
            && domains.is_empty()
        {
            return Err(MineplanningError::InvalidInput(
                "allowed_domains cannot be empty when specified".into(),
            ));
        }
        for (name, val) in [
            ("max_dip_change_deg", max_dip_change_deg),
            ("max_strike_change_deg", max_strike_change_deg),
        ] {
            if let Some(v) = val
                && !(v.is_finite() && (0.0..=180.0).contains(&v))
            {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be in [0, 180]; got {v}"
                )));
            }
        }
        if let Some(xf) = max_exclusion_fraction
            && !(xf.is_finite() && (0.0..=1.0).contains(&xf))
        {
            return Err(MineplanningError::InvalidInput(format!(
                "max_exclusion_fraction must be in [0, 1]; got {xf}"
            )));
        }
        Ok(Self {
            length_m,
            true_width_m,
            skins_m,
            cutoff_grade,
            grade_attr,
            wall_step_cells,
            objective,
            max_waste_fraction,
            allowed_domains,
            max_dip_change_deg,
            max_strike_change_deg,
            max_exclusion_fraction,
            stope_development_cost: 0.0,
        })
    }

    /// The same rules with a fixed development cost per stope, finite and at least 0.
    pub fn with_stope_development_cost(mut self, cost: f64) -> Result<Self, MineplanningError> {
        if !(cost.is_finite() && cost >= 0.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "stope_development_cost must be finite and >= 0; got {cost}"
            )));
        }
        self.stope_development_cost = cost;
        Ok(self)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let parsed: Self = serde_json::from_str(text)
            .map_err(|e| MineplanningError::InvalidInput(format!("not a StopeRules JSON: {e}")))?;
        Self::new(
            parsed.length_m,
            parsed.true_width_m,
            parsed.skins_m,
            parsed.cutoff_grade,
            parsed.grade_attr,
            parsed.wall_step_cells,
            parsed.objective,
            parsed.max_waste_fraction,
            parsed.allowed_domains,
            parsed.max_dip_change_deg,
            parsed.max_strike_change_deg,
            parsed.max_exclusion_fraction,
        )?
        .with_stope_development_cost(parsed.stope_development_cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stope_development_cost_validates_and_loads_from_older_json() {
        let base = StopeRules::new(
            (15.0, 30.0),
            (1.0, 10.0),
            (0.0, 0.0, 0.0, 0.0),
            0.0,
            "au".into(),
            1,
            ObjectiveMode::TotalSubjectToCutoff,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(base.stope_development_cost, 0.0);
        let costed = base.clone().with_stope_development_cost(150_000.0).unwrap();
        let json = costed.to_json().unwrap();
        assert_eq!(StopeRules::from_json(&json).unwrap(), costed);
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(base.clone().with_stope_development_cost(bad).is_err());
        }
        assert!(json.contains("150000.0"), "{json}");
        assert!(StopeRules::from_json(&json.replace("150000.0", "-1.0")).is_err());
        // JSON written before the field existed loads with no development cost.
        let mut old: serde_json::Value = serde_json::from_str(&json).unwrap();
        old.as_object_mut()
            .unwrap()
            .remove("stope_development_cost");
        assert_eq!(StopeRules::from_json(&old.to_string()).unwrap(), base);
    }
}
