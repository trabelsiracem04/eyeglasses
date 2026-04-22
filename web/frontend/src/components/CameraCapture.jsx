import { useEffect, useRef, useState } from 'react'

export default function CameraCapture({ onImageCapture, onError }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const [stream, setStream] = useState(null)
  const [capturedImage, setCapturedImage] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  // Start camera stream
  useEffect(() => {
    const startCamera = async () => {
      try {
        setLoading(true)
        const mediaStream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 }
          },
          audio: false
        })
        
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream
        }
        
        setStream(mediaStream)
        setLoading(false)
      } catch (err) {
        const errorMsg = 
          err.name === 'NotAllowedError' 
            ? 'Camera permission denied. Please allow camera access in your browser settings.'
            : err.name === 'NotFoundError'
            ? 'No camera found on this device.'
            : `Camera error: ${err.message}`
        
        console.error('[ERROR CameraCapture]', errorMsg)
        setError(errorMsg)
        onError?.(errorMsg)
        setLoading(false)
      }
    }

    startCamera()

    // Cleanup
    return () => {
      if (stream) {
        stream.getTracks().forEach(track => track.stop())
      }
    }
  }, [onError])

  // Capture frame from video
  const handleCapture = async () => {
    if (!videoRef.current || !canvasRef.current) return

    try {
      const video = videoRef.current
      const canvas = canvasRef.current
      
      // Set canvas size to match video
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight
      
      // Draw video frame to canvas
      const ctx = canvas.getContext('2d')
      ctx.drawImage(video, 0, 0)
      
      // Convert to blob
      canvas.toBlob((blob) => {
        const file = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' })
        const preview = canvas.toDataURL('image/jpeg')
        setCapturedImage({ file, preview })
      }, 'image/jpeg', 0.95)
    } catch (err) {
      const errorMsg = `Capture error: ${err.message}`
      console.error('[ERROR CameraCapture]', errorMsg)
      setError(errorMsg)
      onError?.(errorMsg)
    }
  }

  // Retake photo
  const handleRetake = () => {
    setCapturedImage(null)
    setError(null)
  }

  // Confirm and use captured photo
  const handleConfirm = () => {
    if (capturedImage?.file) {
      onImageCapture(capturedImage.file)
    }
  }

  // Stop camera stream
  const handleCancel = () => {
    if (stream) {
      stream.getTracks().forEach(track => track.stop())
    }
  }

  // Show error state
  if (error && !capturedImage) {
    return (
      <div className="rounded-premium overflow-hidden bg-white border border-border p-8 flex items-center justify-center min-h-96">
        <div className="text-center space-y-4">
          <svg viewBox="0 0 24 24" className="w-12 h-12 mx-auto text-text-secondary" fill="none" stroke="currentColor" strokeWidth="1.5">
            <circle cx="12" cy="12" r="10" />
            <path d="M12 8v4M12 16h.01" />
          </svg>
          <p className="text-text-secondary font-jost font-light text-base">{error}</p>
        </div>
      </div>
    )
  }

  // Loading state
  if (loading) {
    return (
      <div className="rounded-premium overflow-hidden bg-white border border-border p-8 flex items-center justify-center min-h-96">
        <div className="text-center">
          <div className="inline-block w-8 h-8 border-2 border-accent border-t-transparent rounded-full animate-spin mb-4"></div>
          <p className="text-text-muted font-jost font-light">Accessing camera...</p>
        </div>
      </div>
    )
  }

  // Preview captured image
  if (capturedImage) {
    return (
      <div className="rounded-premium overflow-hidden bg-white border border-border p-8 flex flex-col">
        <p className="text-text-muted text-[12px] font-jost font-medium mb-4 uppercase tracking-[0.08em]">
          Review Photo
        </p>
        
        <div className="flex-1 flex items-center justify-center mb-6">
          <img 
            src={capturedImage.preview} 
            alt="Captured" 
            className="max-w-full max-h-80 object-contain rounded-premium"
          />
        </div>

        <div className="space-y-3">
          <button
            onClick={handleConfirm}
            className="w-full py-4 px-6 rounded-[2px] bg-bg-dark hover:bg-bg-dark-hover text-text-on-dark font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200"
          >
            Use This Photo
          </button>
          
          <button
            onClick={handleRetake}
            className="w-full py-3 px-6 rounded-premium border border-border-strong bg-bg-primary hover:bg-bg-dark hover:text-text-on-dark text-text-primary font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200"
          >
            Retake Photo
          </button>
        </div>
      </div>
    )
  }

  // Live camera view
  return (
    <div className="rounded-premium overflow-hidden bg-black border border-border flex flex-col">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        className="w-full aspect-video object-cover"
        onLoadedMetadata={() => console.log('[DEBUG CameraCapture] Video stream started')}
      />
      
      <canvas ref={canvasRef} className="hidden" />

      <div className="bg-white p-6 space-y-3">
        <button
          onClick={handleCapture}
          className="w-full py-4 px-6 rounded-[2px] bg-bg-dark hover:bg-bg-dark-hover text-text-on-dark font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200"
        >
          Capture Photo
        </button>
        
        <button
          onClick={handleCancel}
          className="w-full py-3 px-6 rounded-premium border border-border-strong bg-bg-primary hover:bg-bg-dark hover:text-text-on-dark text-text-primary font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}
