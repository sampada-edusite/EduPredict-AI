import { useEffect, useState } from 'react'
import { api, errorMessage } from '../lib/api'
import { dateTime } from '../lib/format'
import { ErrorState, LoadingBlock, Modal, ResultBadge } from './ui'
import { ContributionList, RecommendationList } from './PredictionResult'

const LABELS = {
  study_hours_per_week: ['Study hours / week', ' h'],
  attendance_pct: ['Attendance', '%'],
  previous_marks: ['Previous marks', '%'],
  assignments_completed_pct: ['Assignments completed', '%'],
  sleep_hours_per_day: ['Sleep / day', ' h'],
  extracurricular_level: ['Extracurricular', ''],
  family_income_category: ['Family income', ''],
}

/** Modal showing a stored prediction (fetched by id so details are always complete). */
export default function PredictionDetail({ predictionId, onClose }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!predictionId) return
    setData(null)
    setError(null)
    api.prediction(predictionId).then(setData).catch((e) => setError(errorMessage(e)))
  }, [predictionId])

  return (
    <Modal open={!!predictionId} onClose={onClose} title="Prediction details" wide>
      {error ? (
        <ErrorState message={error} />
      ) : !data ? (
        <LoadingBlock rows={6} />
      ) : (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-canvas p-4">
            <div>
              <p className="text-base font-semibold text-ink">{data.student_name}</p>
              <p className="text-xs text-muted">{data.student_id} · {dateTime(data.created_at)} · source: {data.source}</p>
            </div>
            <div className="flex items-center gap-3">
              <ResultBadge result={data.predicted_result} />
              <span className="text-sm text-ink-2">
                confidence <b className="text-ink">{(data.confidence * 100).toFixed(1)}%</b> · risk <b className="text-ink">{data.risk_level}</b>
              </span>
            </div>
          </div>
          <div>
            <h4 className="mb-2 text-sm font-semibold">Inputs</h4>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {Object.entries(LABELS).map(([k, [label, unit]]) => (
                <div key={k} className="rounded-xl border border-line p-3">
                  <p className="text-[11px] text-muted">{label}</p>
                  <p className="text-sm font-semibold text-ink">{data.inputs?.[k] ?? '—'}{data.inputs?.[k] != null && unit}</p>
                </div>
              ))}
            </div>
          </div>
          <div className="grid gap-5 md:grid-cols-2">
            <div>
              <h4 className="mb-2 text-sm font-semibold">Contributing features</h4>
              {data.contributions?.length ? (
                <ContributionList items={data.contributions} />
              ) : (
                <p className="text-xs text-muted">Not computed for batch predictions.</p>
              )}
            </div>
            <div>
              <h4 className="mb-2 text-sm font-semibold">Suggested actions</h4>
              <RecommendationList items={data.recommendations || []} />
            </div>
          </div>
          <p className="text-[11px] text-muted">Model: {data.model_name} · version {data.model_version ?? 'local'} · probability (At Risk) {(data.probability_at_risk * 100).toFixed(1)}%</p>
        </div>
      )}
    </Modal>
  )
}

export { LABELS as FEATURE_DISPLAY }
