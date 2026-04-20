import { useCallback, useRef } from 'react'
import { useStore } from '../store'
import type { WSMessage } from '../types'

const WS_URL = import.meta.env.VITE_WS_URL ?? 'ws://localhost:8000/ws/generate'

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null)
  const {
    setIsGenerating,
    setModelInfo,
    pushSnapshot,
    resetGeneration,
    modelInfo,
    temperature,
    maxNewTokens,
  } = useStore()

  const connect = useCallback(
    (prompt: string) => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.close()
      }

      resetGeneration()
      setIsGenerating(true)

      const ws = new WebSocket(WS_URL)
      wsRef.current = ws

      ws.onopen = () => {
        // Send generation request right after connection
        ws.send(
          JSON.stringify({
            prompt,
            max_new_tokens: maxNewTokens,
            temperature,
            top_p: 0.9,
          })
        )
      }

      ws.onmessage = (event) => {
        const msg: WSMessage = JSON.parse(event.data)

        switch (msg.type) {
          case 'model_info':
            setModelInfo(msg)
            break
          case 'snapshot':
            pushSnapshot(msg)
            break
          case 'done':
            setIsGenerating(false)
            break
          case 'error':
            console.error('[WS] Error:', msg.message)
            setIsGenerating(false)
            break
          case 'status':
            console.log('[WS] Status:', msg.status, msg.detail)
            break
        }
      }

      ws.onerror = (e) => {
        console.error('[WS] Connection error', e)
        setIsGenerating(false)
      }

      ws.onclose = () => {
        setIsGenerating(false)
      }
    },
    [resetGeneration, setIsGenerating, setModelInfo, pushSnapshot, temperature, maxNewTokens]
  )

  const disconnect = useCallback(() => {
    wsRef.current?.close()
    setIsGenerating(false)
  }, [setIsGenerating])

  return { connect, disconnect }
}
