export default function GlassesGrid({ glasses, selectedGlasses, onSelect, disabled }) {
  return (
    <div className="grid grid-cols-2 gap-4">
      {glasses.map((glasses_item) => (
        <button
          key={glasses_item.id}
          onClick={() => onSelect(glasses_item.id)}
          disabled={disabled}
          className={`
            group p-3 rounded-premium border-2 transition-all duration-200
            flex flex-col items-center justify-center gap-2 min-h-36
            ${selectedGlasses === glasses_item.id
              ? 'border-gold bg-gold/3 shadow-md-premium'
              : 'border-border-light bg-white hover:border-gold/50 hover:shadow-lg-premium'
            }
            ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer hover:scale-105'}
          `}
        >
          {/* Glasses Preview Image */}
          <div className="w-16 h-16 bg-light-bg rounded-lg flex items-center justify-center overflow-hidden border border-border-light/50">
            {glasses_item.image_url ? (
              <img
                src={glasses_item.image_url}
                alt={glasses_item.name}
                className="h-full w-full object-contain"
              />
            ) : (
              <div className="text-gray-400 text-2xl">👓</div>
            )}
          </div>
          
          {/* Glasses Name */}
          <p className={`
            text-xs font-semibold text-center line-clamp-2 transition-colors duration-200
            ${selectedGlasses === glasses_item.id
              ? 'text-dark'
              : 'text-dark group-hover:text-gold'
            }
          `}>
            {glasses_item.name}
          </p>
          
          {/* Selected Indicator */}
          {selectedGlasses === glasses_item.id && (
            <div className="flex items-center gap-1 text-xs font-bold text-gold">
              <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd" />
              </svg>
              ✓
            </div>
          )}
        </button>
      ))}
    </div>
  )
}
