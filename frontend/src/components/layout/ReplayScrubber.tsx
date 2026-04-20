import { useStore } from '../../store'

export default function ReplayScrubber() {
  const {
    snapshots,
    selectedStep,
    setSelectedStep,
    isGenerating,
    generatedText,
  } = useStore()

  if (snapshots.length === 0) return null

  const isLive = selectedStep === -1
  const displayStep = isLive ? snapshots.length - 1 : selectedStep
  const snap = snapshots[displayStep]

  return (
    <div className="replay-bar">
      {/* Live / scrub toggle */}
      <button
        className={`replay-live-btn ${isLive ? 'active' : ''}`}
        onClick={() => setSelectedStep(-1)}
        title="Jump to latest token"
      >
        {isLive ? (
          <span className="flex items-center gap-1">
            <span className="live-dot" /> LIVE
          </span>
        ) : (
          'Jump to live'
        )}
      </button>

      {/* Scrubber */}
      <div className="replay-scrubber-wrap">
        <input
          type="range"
          min={0}
          max={snapshots.length - 1}
          step={1}
          value={displayStep}
          onChange={(e) => setSelectedStep(Number(e.target.value))}
          className="slider-full"
          disabled={isGenerating && isLive}
        />
        {/* Token labels beneath scrubber */}
        <div className="replay-tokens">
          {snapshots.map((s, i) => (
            <span
              key={i}
              className={`replay-token ${i === displayStep ? 'active' : ''}`}
              onClick={() => setSelectedStep(i)}
              title={`Step ${i}: "${s.token_str}"`}
            >
              {s.token_str.length > 3
                ? s.token_str.slice(0, 2) + '·'
                : s.token_str}
            </span>
          ))}
        </div>
      </div>

      {/* Step info */}
      <div className="replay-info">
        <span className="replay-step">
          {displayStep + 1} / {snapshots.length}
        </span>
        {snap && (
          <span className="replay-token-display font-mono">
            &ldquo;{snap.token_str}&rdquo;
          </span>
        )}
        {snap && (
          <span className="text-xs text-text-muted font-mono">
            {snap.step_time_ms.toFixed(1)}ms
          </span>
        )}
      </div>
    </div>
  )
}
