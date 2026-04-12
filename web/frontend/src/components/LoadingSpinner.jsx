export default function LoadingSpinner() {
  return (
    <div className="flex flex-col items-center justify-center py-12 px-4">
      {/* Animated Spinner */}
      <div className="relative w-16 h-16 mb-6">
        <div className="absolute inset-0 rounded-full border-4 border-gold/20"></div>
        <div 
          className="absolute inset-0 rounded-full border-4 border-transparent border-t-gold border-r-gold animate-spin"
          style={{ animationDuration: '2s' }}
        ></div>
      </div>

      {/* Loading Text */}
      <p className="text-lg font-semibold text-dark">
        Processing your photo...
      </p>
      <p className="text-sm text-gray-600 mt-2">
        Detecting face and applying glasses
      </p>

      {/* Subtle animation dots */}
      <div className="flex gap-2 mt-6">
        {[0, 1, 2].map((i) => (
          <div
            key={i}
            className="w-2 h-2 bg-gold rounded-full"
            style={{
              animation: `pulse 1.4s ease-in-out infinite`,
              animationDelay: `${i * 0.2}s`,
            }}
          ></div>
        ))}
      </div>

      <style>{`
        @keyframes pulse {
          0%, 80%, 100% {
            opacity: 0.3;
            transform: scale(1);
          }
          40% {
            opacity: 1;
            transform: scale(1.2);
          }
        }
      `}</style>
    </div>
  )
}
