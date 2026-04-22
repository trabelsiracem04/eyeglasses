export default function LoadingOverlay({ isVisible, message = 'Processing...', progress = null }) {
  if (!isVisible) return null

  return (
    <div className="fixed inset-0 bg-[rgba(250,247,242,0.92)] flex items-center justify-center z-50">
      <div className="bg-white rounded-premium p-8 shadow-md-warm border border-border text-center max-w-sm mx-auto">
        {/* Spinner */}
        <div className="mb-6 flex justify-center">
          <div className="relative w-16 h-16">
            <div className="absolute inset-0 rounded-full border-2 border-border"></div>
            <div
              className="absolute inset-0 rounded-full border-2 border-transparent border-t-accent border-r-accent animate-spin"
              style={{ animationDuration: '1s' }}
            ></div>
          </div>
        </div>

        {/* Message */}
        <h3 className="font-cormorant text-text-primary text-[30px] font-medium mb-2 leading-none">
          {message}
        </h3>

        {/* Progress Bar */}
        {progress !== null && (
          <div className="mt-6">
            <div className="w-full h-2 bg-bg-secondary rounded-premium overflow-hidden">
              <div
                className="h-full bg-accent transition-all duration-300"
                style={{ width: `${Math.min(progress, 100)}%` }}
              ></div>
            </div>
            <p className="text-text-muted text-xs mt-2 font-jost">
              {Math.round(progress)}%
            </p>
          </div>
        )}

        {/* Subtle hint */}
        <p className="text-text-secondary text-sm mt-4 font-jost font-light">
          Finding the perfect fit...
        </p>
      </div>
    </div>
  )
}
