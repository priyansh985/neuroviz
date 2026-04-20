import { useState, useEffect } from 'react'
import { useStore } from '../../store'
import { useWebSocket } from '../../hooks/useWebSocket'
import type { AvailableModel, HealthInfo } from '../../types'

const API = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export default function Sidebar() {
  const {
    modelInfo, isGenerating, isLoading,
    temperature, maxNewTokens, topK,
    setAvailableModels, setHealth, setIsLoading, setModelInfo,
    setTemperature, setMaxNewTokens, setTopK,
    availableModels, health,
  } = useStore()

  const { connect, disconnect } = useWebSocket()

  const [selectedModel, setSelectedModel] = useState('')
  const [prompt, setPrompt] = useState('')
  const [hfToken, setHfToken] = useState('')
  const [quantize, setQuantize] = useState(false)
  const [loadError, setLoadError] = useState('')

  // Fetch models + health on mount
  useEffect(() => {
    fetch(`${API}/models`)
      .then((r) => r.json())
      .then((d) => {
        setAvailableModels(d.models)
        if (d.models.length > 0) setSelectedModel(d.models[0].id)
      })
      .catch(() => {})

    const pollHealth = () => {
      fetch(`${API}/health`)
        .then((r) => r.json())
        .then((d: HealthInfo) => setHealth(d))
        .catch(() => {})
    }
    pollHealth()
    const iv = setInterval(pollHealth, 3000)
    return () => clearInterval(iv)
  }, [setAvailableModels, setHealth])

  const handleLoad = async () => {
    setLoadError('')
    setIsLoading(true)
    try {
      const res = await fetch(`${API}/load`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_name: selectedModel,
          quantize_4bit: quantize,
          hf_token: hfToken || undefined,
          top_k: topK,
          capture_hidden: true,
        }),
      })
      const data = await res.json()
      if (data.type === 'model_info') {
        setModelInfo(data)
      } else if (data.error) {
        setLoadError(data.error)
      }
    } catch (e: any) {
      setLoadError(e.message)
    } finally {
      setIsLoading(false)
    }
  }

  const handleUnload = async () => {
    await fetch(`${API}/unload`, { method: 'POST' })
    setModelInfo(null as any)
  }

  const handleGenerate = () => {
    if (!prompt.trim() || !modelInfo) return
    connect(prompt.trim())
  }

  const currentModel = availableModels.find((m) => m.id === selectedModel)

  return (
    <aside className="sidebar">
      {/* ── Header ── */}
      <div className="sidebar-header">
        <div className="logo">
          <span className="logo-dot" />
          NeuroViz
        </div>
        <span className="text-xs text-text-muted font-mono">v0.1</span>
      </div>

      {/* ── System health ── */}
      {health && (
        <div className="health-bar">
          <div className="health-item">
            <span className="health-label">Device</span>
            <span className="health-value">{health.device.toUpperCase()}</span>
          </div>
          <div className="health-item">
            <span className="health-label">RAM</span>
            <span className="health-value">
              {health.ram_used_gb.toFixed(1)} / {health.ram_total_gb.toFixed(1)} GB
            </span>
          </div>
          {health.gpu && (
            <div className="health-item">
              <span className="health-label">VRAM</span>
              <span className="health-value">
                {health.gpu.vram_used_gb.toFixed(1)} / {health.gpu.vram_total_gb.toFixed(1)} GB
              </span>
            </div>
          )}
        </div>
      )}

      {/* ── Model selector ── */}
      <section className="sidebar-section">
        <h4 className="section-title">Model</h4>

        <select
          className="select-full"
          value={selectedModel}
          onChange={(e) => setSelectedModel(e.target.value)}
          disabled={isLoading || !!modelInfo}
        >
          {availableModels.map((m: AvailableModel) => (
            <option key={m.id} value={m.id}>
              {m.id}
            </option>
          ))}
        </select>

        {currentModel && (
          <p className="text-xs text-text-muted mt-1">{currentModel.description}</p>
        )}

        {currentModel?.requires_auth && !modelInfo && (
          <input
            className="input-full mt-2"
            type="password"
            placeholder="HuggingFace token (required)"
            value={hfToken}
            onChange={(e) => setHfToken(e.target.value)}
          />
        )}

        <label className="checkbox-row mt-2">
          <input
            type="checkbox"
            checked={quantize}
            onChange={(e) => setQuantize(e.target.checked)}
            disabled={!!modelInfo}
          />
          <span>4-bit quantization (saves VRAM)</span>
        </label>

        {loadError && (
          <p className="error-text mt-1">{loadError}</p>
        )}

        <div className="flex gap-2 mt-3">
          {!modelInfo ? (
            <button
              className="btn-primary flex-1"
              onClick={handleLoad}
              disabled={isLoading || !selectedModel}
            >
              {isLoading ? 'Loading…' : 'Load model'}
            </button>
          ) : (
            <button className="btn-danger flex-1" onClick={handleUnload}>
              Unload
            </button>
          )}
        </div>

        {modelInfo && (
          <div className="model-badge mt-2">
            <span className="status-dot active" />
            <span className="font-mono text-xs truncate">{modelInfo.model_name}</span>
            <span className="text-xs text-text-muted ml-auto">
              {modelInfo.num_layers}L · {modelInfo.num_heads}H
            </span>
          </div>
        )}
      </section>

      {/* ── Prompt ── */}
      <section className="sidebar-section">
        <h4 className="section-title">Prompt</h4>
        <textarea
          className="textarea-full"
          rows={4}
          placeholder="Enter a prompt to analyze…"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          disabled={isGenerating}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && e.metaKey) handleGenerate()
          }}
        />
        <div className="flex gap-2 mt-2">
          <button
            className="btn-primary flex-1"
            onClick={handleGenerate}
            disabled={!modelInfo || isGenerating || !prompt.trim()}
          >
            {isGenerating ? (
              <span className="flex items-center gap-2 justify-center">
                <span className="spinner" /> Generating…
              </span>
            ) : (
              '⌘↵ Run'
            )}
          </button>
          {isGenerating && (
            <button className="btn-secondary" onClick={disconnect}>
              Stop
            </button>
          )}
        </div>
      </section>

      {/* ── Generation settings ── */}
      <section className="sidebar-section">
        <h4 className="section-title">Settings</h4>

        <div className="setting-row">
          <label>Max tokens</label>
          <span>{maxNewTokens}</span>
        </div>
        <input
          type="range" min={10} max={500} step={10}
          value={maxNewTokens}
          onChange={(e) => setMaxNewTokens(Number(e.target.value))}
          className="slider-full"
        />

        <div className="setting-row mt-3">
          <label>Temperature</label>
          <span>{temperature.toFixed(2)}</span>
        </div>
        <input
          type="range" min={0} max={2} step={0.05}
          value={temperature}
          onChange={(e) => setTemperature(Number(e.target.value))}
          className="slider-full"
        />

        <div className="setting-row mt-3">
          <label>Top-K neurons captured</label>
          <span>{topK}</span>
        </div>
        <input
          type="range" min={16} max={256} step={16}
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          className="slider-full"
        />
      </section>

      {/* ── Footer ── */}
      <div className="sidebar-footer">
        <p className="text-xs text-text-muted">
          Open models via HuggingFace Transformers
        </p>
      </div>
    </aside>
  )
}
