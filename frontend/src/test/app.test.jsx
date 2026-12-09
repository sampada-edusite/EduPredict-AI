import { describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { validate, FIELDS } from '../pages/Predict'
import PredictionsTable from '../components/PredictionsTable'
import Layout, { NAV } from '../components/Layout'

vi.mock('../lib/api', () => ({
  api: { health: () => Promise.resolve({ model_loaded: true, model_name: 'Decision Tree', model_version: '2' }) },
  API_BASE_URL: 'http://test',
  errorMessage: (e) => String(e),
}))

const valid = {
  student_name: 'Aditi Sharma', student_id: 'STU-1',
  study_hours_per_week: '10', attendance_pct: '90', previous_marks: '70', assignments_completed_pct: '80',
  sleep_hours_per_day: '7', extracurricular_level: 'Low', family_income_category: 'Middle',
}

describe('prediction form validation', () => {
  it('accepts a complete, in-range form', () => {
    expect(validate(valid)).toEqual({})
  })
  it('requires every field', () => {
    const errors = validate({ ...valid, sleep_hours_per_day: '', family_income_category: '' })
    expect(errors.sleep_hours_per_day).toBe('Required')
    expect(errors.family_income_category).toBe('Required')
  })
  it('enforces numeric ranges and ID format', () => {
    const errors = validate({ ...valid, attendance_pct: '120', previous_marks: 'abc', student_id: 'bad id', student_name: 'A' })
    expect(errors.attendance_pct).toMatch(/between 0 and 100/)
    expect(errors.previous_marks).toBe('Must be a number')
    expect(errors.student_id).toBeTruthy()
    expect(errors.student_name).toBeTruthy()
  })
  it('covers all seven model input fields', () => {
    expect(FIELDS.map((f) => f.key)).toHaveLength(7)
  })
})

describe('navigation', () => {
  it('renders every sidebar section', async () => {
    render(<MemoryRouter><Layout /></MemoryRouter>)
    await screen.findByText(/Decision Tree · v2 serving/)
    for (const item of NAV) expect(screen.getAllByText(item.label).length).toBeGreaterThan(0)
    expect(NAV).toHaveLength(9)
  })
})

describe('predictions table', () => {
  const rows = [
    { id: 1, student_id: 'S1', student_name: 'Alice', study_hours_per_week: 5, attendance_pct: 90, previous_marks: 70, predicted_result: 'Pass', confidence: 0.9, created_at: '2026-12-01T10:00:00Z' },
    { id: 2, student_id: 'S2', student_name: 'Bob', study_hours_per_week: 1, attendance_pct: 50, previous_marks: 30, predicted_result: 'At Risk', confidence: 0.8, created_at: '2026-12-02T10:00:00Z' },
  ]
  it('searches and filters', () => {
    render(<PredictionsTable rows={rows} />)
    const search = screen.getAllByLabelText('Search predictions')[0]
    fireEvent.change(search, { target: { value: 'bob' } })
    expect(screen.queryByText('Alice')).toBeNull()
    expect(screen.getByText('Bob')).toBeInTheDocument()
    fireEvent.change(search, { target: { value: '' } })
    fireEvent.change(screen.getAllByLabelText('Filter by result')[0], { target: { value: 'Pass' } })
    expect(screen.getByText('Alice')).toBeInTheDocument()
    expect(screen.queryByText('Bob')).toBeNull()
  })
  it('shows an empty state without data', () => {
    render(<PredictionsTable rows={[]} />)
    expect(screen.getByText('No predictions recorded')).toBeInTheDocument()
  })
})
