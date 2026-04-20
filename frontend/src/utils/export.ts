/**
 * Export utilities
 * Saves the full generation session (all snapshots) as a JSON file
 * that can be loaded for offline analysis.
 */

import type { Snapshot, ModelInfo } from '../types'

export interface ExportSession {
  version: '1.0'
  exported_at: string
  model: ModelInfo
  prompt: string
  snapshots: Snapshot[]
  summary: {
    total_tokens: number
    total_ms: number
    avg_ms_per_token: number
    generated_text: string
  }
}

export function exportSession(
  snapshots: Snapshot[],
  model: ModelInfo,
  prompt: string
): void {
  if (snapshots.length === 0) return

  const totalMs = snapshots.reduce((a, s) => a + s.step_time_ms, 0)
  const generatedText = snapshots.map((s) => s.token_str).join('')

  const session: ExportSession = {
    version: '1.0',
    exported_at: new Date().toISOString(),
    model,
    prompt,
    snapshots,
    summary: {
      total_tokens: snapshots.length,
      total_ms: Math.round(totalMs),
      avg_ms_per_token: Math.round(totalMs / snapshots.length),
      generated_text: generatedText,
    },
  }

  const blob = new Blob([JSON.stringify(session, null, 2)], {
    type: 'application/json',
  })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `neuroviz-${model.model_name}-${Date.now()}.json`
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}

/**
 * Compute summary stats for the stats bar
 */
export function computeStats(snapshots: Snapshot[]) {
  if (snapshots.length === 0) return null

  const stepTimes = snapshots.map((s) => s.step_time_ms)
  const avgMs = stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length
  const maxMs = Math.max(...stepTimes)
  const minMs = Math.min(...stepTimes)

  // Avg top logit confidence (model certainty)
  const avgConf =
    snapshots
      .map((s) => s.top_logits[0]?.[1] ?? 0)
      .reduce((a, b) => a + b, 0) / snapshots.length

  return {
    totalTokens: snapshots.length,
    avgMs: avgMs.toFixed(1),
    maxMs: maxMs.toFixed(1),
    minMs: minMs.toFixed(1),
    tokensPerSec: ((1000 / avgMs)).toFixed(1),
    avgConfidence: (avgConf * 100).toFixed(1),
    generatedText: snapshots.map((s) => s.token_str).join(''),
  }
}
