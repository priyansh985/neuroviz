import { useStore } from '../../store'

export default function TokenConfidence() {
  const { currentSnapshot, snapshots } = useStore()

  const logits = currentSnapshot?.top_logits ?? []
  const maxProb = logits[0]?.[1] ?? 1

  return (
    <div className="panel">
      <h3 className="panel-title">Token confidence</h3>
      <p className="panel-subtitle">
        Top-5 next token candidates — live updated each step
      </p>

      {logits.length === 0 ? (
        <div className="empty-state">Run a prompt to see predictions</div>
      ) : (
        <div className="flex flex-col gap-2 mt-3">
          {logits.map(([tok, prob], i) => (
            <div key={i} className="flex items-center gap-3">
              {/* Token badge */}
              <span
                className="token-badge shrink-0"
                style={{ minWidth: 80, textAlign: 'right' }}
              >
                {JSON.stringify(tok)}
              </span>

              {/* Probability bar */}
              <div className="flex-1 relative h-6 rounded overflow-hidden bg-surface">
                <div
                  className="absolute inset-y-0 left-0 rounded transition-all duration-200"
                  style={{
                    width: `${(prob / maxProb) * 100}%`,
                    background:
                      i === 0
                        ? 'var(--accent)'
                        : `rgba(99,102,241,${0.5 - i * 0.08})`,
                  }}
                />
                <span className="absolute inset-0 flex items-center px-2 text-xs font-mono">
                  {(prob * 100).toFixed(2)}%
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Mini generated text so far */}
      {snapshots.length > 0 && (
        <div className="mt-4 pt-3 border-t border-surface-2">
          <p className="panel-subtitle mb-1">Generated so far</p>
          <p className="text-sm font-mono leading-relaxed text-text-muted break-all">
            {snapshots.map((s) => s.token_str).join('')}
          </p>
        </div>
      )}
    </div>
  )
}
