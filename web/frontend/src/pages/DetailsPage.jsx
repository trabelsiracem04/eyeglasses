import { useParams, useNavigate } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { useApp } from '../contexts/AppContext'
import api from '../api/client'
import LoadingOverlay from '../components/LoadingOverlay'

export default function DetailsPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const { loading, setLoading, error, setError, allGlasses } = useApp()
  const [glasses, setGlasses] = useState(null)

  useEffect(() => {
    const fetchGlasses = async () => {
      try {
        setLoading(true)
        
        // Find in allGlasses first
        let glassesData = allGlasses.find(g => g.id === id)
        
        if (!glassesData) {
          // Fetch from API if not in list
          glassesData = await api.getGlassesById(id)
        }
        
        if (!glassesData) {
          setError('Glasses not found')
          return
        }
        
        setGlasses(glassesData)
        setLoading(false)
      } catch (err) {
        setError(err.message || 'Failed to load glasses details')
        setLoading(false)
      }
    }

    if (!glasses) {
      fetchGlasses()
    }
  }, [id])

  if (!glasses && loading) {
    return <LoadingOverlay isVisible={true} message="Loading details..." />
  }

  if (!glasses) {
    return (
      <div className="min-h-screen bg-bg-primary flex items-center justify-center">
        <div className="text-center">
          <p className="text-text-secondary text-lg mb-6 font-jost font-light">Glasses not found</p>
          <button
            onClick={() => navigate('/glasses')}
            className="px-6 py-3 bg-bg-dark text-text-on-dark font-jost font-medium rounded-premium hover:bg-bg-dark-hover transition-colors duration-200"
          >
            Back to Catalog
          </button>
        </div>
      </div>
    )
  }

  const handleTryOn = () => {
    navigate(`/try-on/${id}`)
  }

  const handlePrevNext = (direction) => {
    const currentIndex = allGlasses.findIndex(g => g.id === id)
    const newIndex = direction === 'prev'
      ? (currentIndex - 1 + allGlasses.length) % allGlasses.length
      : (currentIndex + 1) % allGlasses.length
    
    navigate(`/glasses/${allGlasses[newIndex].id}`)
  }

  return (
    <div className="min-h-screen bg-bg-primary py-12 md:py-20">
      <LoadingOverlay isVisible={loading} message="Loading..." />

      <div className="max-w-container mx-auto px-6 md:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_1fr] gap-8 items-start">
          {/* Left: Image */}
          <div className="rounded-premium overflow-hidden bg-white border border-border aspect-square flex items-center justify-center p-10">
            {glasses.image_url ? (
              <img
                src={glasses.image_url}
                alt={glasses.name}
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-text-muted">
                <svg viewBox="0 0 24 24" className="w-14 h-14" fill="none" stroke="currentColor" strokeWidth="1.25">
                  <circle cx="7" cy="14" r="3.2" />
                  <circle cx="17" cy="14" r="3.2" />
                  <path d="M10.2 14h3.6M3.5 14H2.5M21.5 14h-1M4.2 12.3l1-2.3h13.6l1 2.3" />
                </svg>
              </div>
            )}
          </div>

          {/* Right: Details */}
          <div className="space-y-8 bg-bg-secondary border border-border rounded-premium p-8 md:p-10">
            {/* Header */}
            <div>
              <div className="mb-2 text-accent-light text-[11px] font-jost font-medium uppercase tracking-[0.08em]">
                {glasses.category}
              </div>
              <h1 className="font-cormorant text-[40px] md:text-[44px] font-medium text-text-primary mb-3 leading-none">
                {glasses.name}
              </h1>
              <p className="font-jost font-light text-[15px] text-text-secondary leading-[1.8]">
                {glasses.description}
              </p>
            </div>

            {/* Price */}
            <div className="pb-6 border-b border-border">
              <p className="text-text-muted text-[12px] font-jost font-normal mb-2 uppercase tracking-[0.08em]">Price</p>
              <p className="font-jost text-[22px] font-medium text-accent">
                ${glasses.price}
              </p>
            </div>

            {/* Features */}
            <div>
              <p className="text-text-muted text-[12px] font-jost font-normal mb-4 uppercase tracking-[0.08em]">Features</p>
              <ul className="space-y-3">
                {glasses.features && glasses.features.map((feature, i) => (
                  <li key={i} className="flex items-start gap-3">
                    <svg viewBox="0 0 24 24" className="w-4 h-4 mt-1 text-accent-light" fill="none" stroke="currentColor" strokeWidth="1.75">
                      <path d="M5 12.5l4 4 10-10" />
                    </svg>
                    <span className="text-text-secondary font-jost font-light text-[15px] leading-[1.7]">{feature}</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* CTA Button */}
            <button
              onClick={handleTryOn}
              className="
                w-full py-4 px-6 rounded-[2px]
                bg-bg-dark hover:bg-bg-dark-hover
                text-text-on-dark font-jost font-medium text-sm uppercase tracking-[0.08em]
                transition-colors duration-200
              "
            >
              Virtual Try-On →
            </button>

            {/* Navigation */}
            <div className="flex items-center justify-between pt-2 text-sm">
              <button onClick={() => handlePrevNext('prev')} className="bg-transparent border-0 p-0 text-text-muted hover:text-text-primary normal-case tracking-normal font-jost" title="Previous">
                ← Previous
              </button>
              <button onClick={() => navigate('/glasses')} className="bg-transparent border-0 p-0 text-text-muted hover:text-text-primary normal-case tracking-normal font-jost">
                ← Back to catalog
              </button>
              <button onClick={() => handlePrevNext('next')} className="bg-transparent border-0 p-0 text-text-muted hover:text-text-primary normal-case tracking-normal font-jost" title="Next">
                Next →
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
