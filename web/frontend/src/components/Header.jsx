import { useContext } from 'react'
import { SessionContext } from '../contexts/SessionContext'

export default function Header() {
  const { currentPage } = useContext(SessionContext)

  const steps = [
    { page: 1, label: 'Upload', icon: '📸' },
    { page: 2, label: 'Select', icon: '👓' },
    { page: 3, label: 'Try On', icon: '✨' },
  ]

  return (
    <header className="bg-gradient-to-r from-navy via-charcoal to-dark shadow-lg-premium sticky top-0 z-50">
      <div className="max-w-full mx-auto px-6 md:px-8 py-6">
        {/* Top row: Logo + Title */}
        <div className="flex items-center gap-3 mb-6">
          <div className="flex items-center justify-center w-10 h-10 rounded-lg bg-gold/10 border border-gold/30">
            <span className="text-lg">👓</span>
          </div>
          
          <div>
            <h1 className="text-white text-2xl md:text-3xl font-bold tracking-tight">
              Virtual Glasses Try-On
            </h1>
            <p className="text-gold/70 text-xs md:text-sm font-medium">
              Find your perfect pair
            </p>
          </div>
        </div>

        {/* Breadcrumbs */}
        <div className="flex items-center justify-center gap-2 md:gap-4">
          {steps.map((step, index) => (
            <div key={step.page} className="flex items-center gap-2 md:gap-4">
              {/* Step */}
              <div
                className={`
                  flex items-center gap-2 px-3 md:px-4 py-2 rounded-lg transition-all duration-200
                  ${currentPage === step.page
                    ? 'bg-gold/20 border border-gold/50 text-gold'
                    : currentPage > step.page
                    ? 'bg-green-500/20 border border-green-500/50 text-green-300'
                    : 'bg-gray-600/20 border border-gray-500/30 text-gray-400'
                  }
                `}
              >
                <span className="text-lg">{step.icon}</span>
                <span className="font-semibold text-sm md:text-base">{step.label}</span>
                {currentPage === step.page && (
                  <span className="ml-1 text-xs">●</span>
                )}
                {currentPage > step.page && (
                  <span className="ml-1">✓</span>
                )}
              </div>

              {/* Separator */}
              {index < steps.length - 1 && (
                <div className="text-gray-500 text-lg md:text-2xl">→</div>
              )}
            </div>
          ))}
        </div>
      </div>
    </header>
  )
}

