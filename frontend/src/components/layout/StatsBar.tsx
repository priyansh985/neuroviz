import { useStore } from '../../store'
import { computeStats, exportSession } from '../../utils/export'
import { useState } from 'react'

export default function StatsBar() {
  const { snapshots, modelInfo, generatedText, isGenerating } = useStore()
  const [copied, setCopied] = useState(false)
  const [prompt] = useState('')   // prompt state lives in Sidebar, passed via store if needed

  const stats = computeStats(snapshots)
  if (!stats && !isGenerating) return null

  const handleExport = () => {
    if (!modelInfo || snapshots.length === 0) return
    exportSession(snapshots, modelInfo, prompt)
  }

  const handleCopy = () => {
    navigator.clipboard.writeText(generatedText)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  return (
    <div className="stats-bar">
      {stats && (
        <>
          <div className="stat-item">
            <span className="stat-label">Tokens</span>
            <span className="stat-value">{stats.totalTokens}</span>
          </div>
          <div className="stat-sep" />
          <div className="stat-item">
            <span className="stat-label">Avg latency</span>
            <span className="stat-value font-mono">{stats.avgMs}ms</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Throughput</span>
            <span className="stat-value font-mono">{stats.tokensPerSec} tok/s</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Min / Max</span>
            <span className="stat-value font-mono">
              {stats.minMs}ms / {stats.maxMs}ms
            </span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Avg confidence</span>
            <span className="stat-value font-mono">{stats.avgConfidence}%</span>
          </div>

          <div className="ml-auto flex gap-2">
            <button className="btn-secondary-sm" onClick={handleCopy}>
              {copied ? '✓ Copied' : 'Copy text'}
            </button>
            <button className="btn-secondary-sm" onClick={handleExport}>
              Export JSON
            </button>
          </div>
        </>
      )}

      {isGenerating && !stats && (
        <div className="flex items-center gap-2 text-xs text-text-muted">
          <span className="spinner" />
          Starting generation…
        </div>
      )}
    </div>
  )
}
