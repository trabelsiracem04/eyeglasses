import { Link } from 'react-router-dom'

export default function GlassesCard({ glasses, onSelect }) {
  return (
    <div
      onClick={() => onSelect(glasses)}
      className="
        group cursor-pointer rounded-premium overflow-hidden
        bg-white border border-border shadow-sm-warm hover:shadow-md-warm
        transition-colors duration-200
      "
    >
      {/* Image Container */}
      <div className="relative aspect-[4/3] bg-bg-secondary overflow-hidden p-8">
        {glasses.image_url ? (
          <img
            src={glasses.image_url}
            alt={glasses.name}
            className="w-full h-full object-contain"
          />
        ) : (
          <div className="w-full h-full flex items-center justify-center text-text-muted">
            <svg viewBox="0 0 24 24" className="w-12 h-12" fill="none" stroke="currentColor" strokeWidth="1.25">
              <circle cx="7" cy="14" r="3.2" />
              <circle cx="17" cy="14" r="3.2" />
              <path d="M10.2 14h3.6M3.5 14H2.5M21.5 14h-1M4.2 12.3l1-2.3h13.6l1 2.3" />
            </svg>
          </div>
        )}
      </div>

      {/* Info Section */}
      <div className="p-5 md:p-6">
        <h3 className="font-cormorant text-text-primary text-[20px] font-medium mb-1 truncate">
          {glasses.name}
        </h3>
        
        <p className="font-jost text-text-secondary text-[13px] font-light mb-4 line-clamp-2 min-h-[40px]">
          {glasses.description}
        </p>

        {/* Price and Category */}
        <div className="flex items-center justify-between mb-4 pb-4 border-b border-border">
          <span className="font-jost text-accent font-medium text-base">
            ${glasses.price}
          </span>
          <span className="text-[11px] bg-bg-secondary text-text-muted px-3 py-1 rounded-full uppercase tracking-[0.08em] font-jost font-normal">
            {glasses.category}
          </span>
        </div>

        {/* Features */}
        <div className="mb-4">
          <div className="flex flex-wrap gap-2">
            {glasses.features && glasses.features.slice(0, 2).map((feature, i) => (
              <span key={i} className="text-[12px] text-text-muted bg-bg-secondary px-2 py-1 rounded-[2px] font-jost font-light">
                {feature}
              </span>
            ))}
          </div>
        </div>

        {/* View Details Button */}
        <Link
          to={`/glasses/${glasses.id}`}
          onClick={(e) => e.stopPropagation()}
          className="
            block w-full text-center py-3 px-4 rounded-premium
            border border-border-strong bg-bg-primary text-text-primary no-underline hover:no-underline
            hover:bg-bg-dark hover:text-text-on-dark
            transition-colors duration-200
            text-[12px] uppercase tracking-[0.08em] font-jost font-medium
          "
        >
          View Details
        </Link>
      </div>
    </div>
  )
}
