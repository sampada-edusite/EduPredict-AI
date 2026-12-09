import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Line, LineChart, Pie, PieChart, ResponsiveContainer, Scatter,
  ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { BarChart3, LineChart as LineIcon, PieChart as PieIcon, ScatterChart as ScatterIcon, Sigma } from 'lucide-react'
import { Card, CardHeader, ChartTooltip, EmptyState, Legend } from './ui'
import { ANIMATE, CHART } from '../lib/format'

const axisProps = { stroke: CHART.axis, fontSize: 11, tickLine: false, axisLine: false }

export function ChartCard({ title, subtitle, icon, children, action, className = '' }) {
  return (
    <Card className={`flex flex-col ${className}`}>
      <CardHeader title={title} subtitle={subtitle} icon={icon} action={action} />
      <div className="flex-1 px-3 pb-4 pt-2 sm:px-5">{children}</div>
    </Card>
  )
}

/* 1. Student Performance Distribution - donut (ordinal bands -> sequential purple ramp) */
export function PerformanceDonut({ data }) {
  const total = (data || []).reduce((s, d) => s + d.count, 0)
  if (!total)
    return (
      <ChartCard title="Student Performance Distribution" subtitle="Previous-marks bands of predicted students" icon={PieIcon}>
        <EmptyState compact icon={PieIcon} title="No predictions yet" description="Bands appear once students have been assessed." />
      </ChartCard>
    )
  const bandColor = (i) => CHART.bands[Math.min(i, CHART.bands.length - 1)]
  return (
    <ChartCard title="Student Performance Distribution" subtitle="Previous-marks bands of predicted students" icon={PieIcon}>
      <div className="flex flex-col items-center gap-4">
        <div className="relative h-48 w-48 shrink-0">
          <ResponsiveContainer>
            <PieChart>
              <Pie isAnimationActive={ANIMATE} data={data} dataKey="count" nameKey="band" innerRadius="64%" outerRadius="96%" paddingAngle={1.5} stroke="#fff" strokeWidth={2} cornerRadius={4}>
                {data.map((d, i) => <Cell key={d.band} fill={bandColor(i)} />)}
              </Pie>
              <Tooltip content={<ChartTooltip formatter={(v) => `${v} (${((v / total) * 100).toFixed(0)}%)`} />} />
            </PieChart>
          </ResponsiveContainer>
          <div className="pointer-events-none absolute inset-0 grid place-items-center text-center">
            <div>
              <p className="text-2xl font-bold text-ink">{total}</p>
              <p className="text-[11px] text-muted">students</p>
            </div>
          </div>
        </div>
        <ul className="w-full space-y-2">
          {data.map((d, i) => (
            <li key={d.band} className="flex items-center gap-2.5 text-sm">
              <span className="h-3 w-3 shrink-0 rounded-[4px]" style={{ background: bandColor(i) }} />
              <span className="min-w-0 truncate text-ink-2">{d.band}</span>
              <span className="ml-auto font-semibold text-ink">{d.count}</span>
              <span className="w-10 text-right text-xs text-muted">{((d.count / total) * 100).toFixed(0)}%</span>
            </li>
          ))}
        </ul>
      </div>
    </ChartCard>
  )
}

/* 2. Monthly Academic Performance - line chart (both series are percentages -> one axis) */
export function MonthlyLine({ data }) {
  if (!data?.length)
    return (
      <ChartCard title="Monthly Academic Performance" subtitle="Predicted pass rate & average previous marks per month" icon={LineIcon}>
        <EmptyState compact icon={LineIcon} title="No monthly history yet" description="This chart fills in as predictions are recorded across months." />
      </ChartCard>
    )
  return (
    <ChartCard
      title="Monthly Academic Performance"
      subtitle="Predicted pass rate & average previous marks per month"
      icon={LineIcon}
      action={<Legend items={[{ label: 'Pass rate', color: CHART.pass }, { label: 'Avg. previous marks', color: CHART.primary, shape: 'diamond' }]} />}
    >
      {data.length === 1 && <p className="mb-1 px-2 text-xs text-muted">Only one month of data so far – a trend needs at least two.</p>}
      <div className="h-64">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <XAxis dataKey="month" {...axisProps} />
            <YAxis domain={[0, 100]} unit="%" {...axisProps} />
            <Tooltip cursor={{ stroke: CHART.grid, strokeWidth: 2 }} content={<ChartTooltip formatter={(v) => (v == null ? '—' : `${v}%`)} />} />
            <Line isAnimationActive={ANIMATE} type="monotone" dataKey="pass_rate" name="Pass rate" stroke={CHART.pass} strokeWidth={2} dot={{ r: 4, strokeWidth: 2, fill: '#fff' }} activeDot={{ r: 6 }} />
            <Line isAnimationActive={ANIMATE} type="monotone" dataKey="avg_previous_marks" name="Avg. previous marks" stroke={CHART.primary} strokeWidth={2} strokeDasharray="5 3" dot={{ r: 4, strokeWidth: 2, fill: '#fff' }} activeDot={{ r: 6 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </ChartCard>
  )
}

/* 3. Pass vs At-Risk Students - grouped bars per attendance band */
export function PassRiskBar({ data }) {
  if (!data?.length)
    return (
      <ChartCard title="Pass vs At-Risk Students" subtitle="Latest prediction per student, by attendance band" icon={BarChart3}>
        <EmptyState compact icon={BarChart3} title="No predictions yet" description="Run predictions to compare outcomes across attendance bands." />
      </ChartCard>
    )
  return (
    <ChartCard
      title="Pass vs At-Risk Students"
      subtitle="Latest prediction per student, by attendance band"
      icon={BarChart3}
      action={<Legend items={[{ label: 'Pass', color: CHART.pass }, { label: 'At Risk', color: CHART.risk }]} />}
    >
      <div className="h-64">
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 18, right: 8, left: -18, bottom: 0 }} barGap={2} barCategoryGap="28%">
            <CartesianGrid stroke={CHART.grid} vertical={false} />
            <XAxis dataKey="band" {...axisProps} />
            <YAxis allowDecimals={false} {...axisProps} />
            <Tooltip cursor={{ fill: '#F4F1FF' }} content={<ChartTooltip />} />
            <Bar isAnimationActive={ANIMATE} dataKey="pass" name="Pass" fill={CHART.pass} radius={[4, 4, 0, 0]} maxBarSize={36}>
              <LabelList dataKey="pass" position="top" fontSize={11} fill="#4A5372" />
            </Bar>
            <Bar isAnimationActive={ANIMATE} dataKey="at_risk" name="At Risk" fill={CHART.risk} radius={[4, 4, 0, 0]} maxBarSize={36}>
              <LabelList dataKey="at_risk" position="top" fontSize={11} fill="#4A5372" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </ChartCard>
  )
}

/* 4. Feature Importance - horizontal bars (single series, one hue) */
export function FeatureImportanceBar({ data, method }) {
  if (!data?.length)
    return (
      <ChartCard title="Feature Importance" subtitle="From the evaluation stage" icon={Sigma}>
        <EmptyState compact icon={Sigma} title="Model not evaluated yet" description="Run the MLOps pipeline to compute feature importance." />
      </ChartCard>
    )
  const rows = data.map((d) => ({ ...d, value: Math.max(0, +d.importance.toFixed(4)) }))
  return (
    <ChartCard title="Feature Importance" subtitle={method || 'Permutation importance on the held-out test split'} icon={Sigma}>
      <div style={{ height: Math.max(160, rows.length * 44) }}>
        <ResponsiveContainer>
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 48, left: 8, bottom: 0 }}>
            <CartesianGrid stroke={CHART.grid} horizontal={false} />
            <XAxis type="number" {...axisProps} />
            <YAxis type="category" dataKey="label" width={150} {...axisProps} tick={{ fill: '#4A5372', fontSize: 12 }} />
            <Tooltip cursor={{ fill: '#F4F1FF' }} content={<ChartTooltip formatter={(v, p) => `${v.toFixed(4)} ± ${p.payload.std.toFixed(4)}`} />} />
            <Bar isAnimationActive={ANIMATE} dataKey="value" name="ROC-AUC drop" fill={CHART.primary} radius={[0, 4, 4, 0]} maxBarSize={22}>
              <LabelList dataKey="value" position="right" fontSize={11} fill="#4A5372" formatter={(v) => v.toFixed(3)} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="px-2 text-[11px] text-muted">Values ≤ 0 mean shuffling the feature did not hurt the model on the test split.</p>
    </ChartCard>
  )
}

/* 5. Attendance vs Performance - scatter, shape + colour encode the predicted result */
const Diamond = ({ cx, cy, fill }) => (
  <path d={`M${cx},${cy - 6}L${cx + 6},${cy}L${cx},${cy + 6}L${cx - 6},${cy}Z`} fill={fill} stroke="#fff" strokeWidth={1.5} fillOpacity={0.9} />
)
const Dot = ({ cx, cy, fill }) => <circle cx={cx} cy={cy} r={5} fill={fill} stroke="#fff" strokeWidth={1.5} fillOpacity={0.85} />

export function AttendanceScatter({ data }) {
  if (!data?.length)
    return (
      <ChartCard title="Attendance vs Performance" subtitle="Each point is a student's latest prediction" icon={ScatterIcon}>
        <EmptyState compact icon={ScatterIcon} title="No data points yet" description="Points appear for predicted students with attendance and previous marks." />
      </ChartCard>
    )
  const pass = data.filter((d) => d.result === 'Pass')
  const risk = data.filter((d) => d.result === 'At Risk')
  const tip = ({ active, payload }) => {
    if (!active || !payload?.length) return null
    const p = payload[0].payload
    return (
      <div className="rounded-xl border border-line bg-white px-3 py-2 text-xs shadow-[var(--shadow-lift)]">
        <p className="font-semibold text-ink">{p.name}</p>
        <p className="text-muted">{p.student_id}</p>
        <p className="mt-1 text-ink-2">Attendance <b>{p.attendance}%</b> · Previous marks <b>{p.previous_marks}%</b></p>
        <p className="text-ink-2">{p.result} · at-risk probability <b>{(p.probability_at_risk * 100).toFixed(0)}%</b></p>
      </div>
    )
  }
  return (
    <ChartCard
      title="Attendance vs Performance"
      subtitle="Each point is a student's latest prediction"
      icon={ScatterIcon}
      action={<Legend items={[{ label: 'Pass', color: CHART.pass }, { label: 'At Risk', color: CHART.risk, shape: 'diamond' }]} />}
    >
      <div className="h-72">
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 10, right: 16, left: -8, bottom: 8 }}>
            <CartesianGrid stroke={CHART.grid} />
            <XAxis type="number" dataKey="attendance" name="Attendance" unit="%" domain={[0, 100]} {...axisProps} label={{ value: 'Attendance %', position: 'insideBottom', offset: -4, fontSize: 11, fill: CHART.axis }} />
            <YAxis type="number" dataKey="previous_marks" name="Previous marks" unit="%" domain={[0, 100]} {...axisProps} />
            <ZAxis range={[60, 60]} />
            <Tooltip content={tip} cursor={{ strokeDasharray: '3 3' }} />
            <Scatter isAnimationActive={ANIMATE} name="Pass" data={pass} fill={CHART.pass} shape={Dot} />
            <Scatter isAnimationActive={ANIMATE} name="At Risk" data={risk} fill={CHART.risk} shape={Diamond} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </ChartCard>
  )
}
