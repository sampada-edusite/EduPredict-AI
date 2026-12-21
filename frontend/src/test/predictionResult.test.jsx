import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import PredictionResult from '../components/PredictionResult'

const base = {
  student_name: 'Test Student', student_id: 'T-1', predicted_result: 'Pass', risk_level: 'Moderate',
  probability_at_risk: 0.35, confidence: 0.65, decision_threshold: 0.4, probability_note: 'Calibrated',
  model_name: 'Logistic Regression', model_version: '5', latency_ms: 3,
  contributions: [], recommendations: [], features_ignored: [], inputs_outside_training_range: [],
}

describe('PredictionResult', () => {
  it('explains the decision cut-off', () => {
    render(<PredictionResult result={base} />)
    expect(screen.getByText(/P\(At Risk\) ≥ 40%/)).toBeInTheDocument()
  })

  it('warns when an input is outside the training range', () => {
    render(<PredictionResult result={{ ...base, inputs_outside_training_range: [
      { feature: 'attendance_pct', label: 'Attendance Percentage', value: 20, training_min: 58.3, training_max: 100 },
    ] }} />)
    expect(screen.getByRole('note')).toHaveTextContent('Attendance Percentage = 20 (trained on 58.3–100)')
  })

  it('shows no range warning for normal inputs', () => {
    render(<PredictionResult result={base} />)
    expect(screen.queryByRole('note')).not.toBeInTheDocument()
  })
})
