import { useContext } from 'react'
import { SessionContext } from '../contexts/SessionContext'
import LoadingSpinner from '../components/LoadingSpinner'

export default function GlassesDetailPage() {
  const { selectedGlassesId, selectedGlassesData, allGlasses, selectGlasses, goToPage, setLoading, setResultAndGo, setError, uploadedPhoto, loading } = useContext(SessionContext)

  const currentIndex = allGlasses.findIndex(g => g.id === selectedGlassesId)
  const hasNext = currentIndex < allGlasses.length - 1
  const hasPrev = currentIndex > 0

  const handlePrevious = () => {
    if (hasPrev) {
      const prevGlasses = allGlasses[currentIndex - 1]
      selectGlasses(prevGlasses.id, prevGlasses)
    }
  }

  const handleNext = () => {
    if (hasNext) {
      const nextGlasses = allGlasses[currentIndex + 1]
      selectGlasses(nextGlasses.id, nextGlasses)
    }
  }

  const handleTryOn = async () => {
    if (!uploadedPhoto || !selectedGlassesId) return

    setLoading(true)
    setError(null)

    try {
      const formData = new FormData()
      formData.append('photo', uploadedPhoto)
      formData.append('glasses_id', selectedGlassesId)

      const response = await fetch('http://localhost:8000/api/tryon', {
        method: 'POST',
        body: formData,
      })

      const data = await response.json()

      if (!response.ok || !data.success) {
        throw new Error(data.message || 'Error processing image')
      }

      setResultAndGo(data)
    } catch (err) {
      console.error('Error applying glasses:', err)
      setError(err.message || 'Failed to apply glasses. Please try again.')
      setLoading(false)
    }
  }

  if (!selectedGlassesData) {
    return <div className="flex-1 flex items-center justify-center text-gray-600">No glasses selected</div>
  }

  return (
    <div className="h-full w-full flex overflow-hidden">
      {/* LEFT COLUMN - Large Glasses Image with Navigation */}
      <div className="w-1/2 border-r border-border-light p-8 overflow-y-auto bg-white flex flex-col items-center justify-center">
        {/* Main Image */}
        <div className="relative mb-8 w-full max-w-sm">
          <div className="rounded-premium-lg overflow-hidden shadow-lg-premium border border-gold/20 bg-light-bg p-8 h-96">
            {selectedGlassesData.image_url ? (
              <img
                src={selectedGlassesData.image_url}
                alt={selectedGlassesData.name}
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-gray-400 text-6xl">
                👓
              </div>
            )}
          </div>
        </div>

        {/* Navigation Arrows */}
        <div className="flex items-center gap-4 mt-8">
          <button
            onClick={handlePrevious}
            disabled={!hasPrev}
            className={`
              p-3 rounded-lg transition-all duration-200
              ${hasPrev
                ? 'bg-gold hover:bg-gold/90 text-dark shadow-md-premium hover:shadow-lg-premium cursor-pointer'
                : 'bg-gray-300 text-gray-600 cursor-not-allowed opacity-50'
              }
            `}
          >
            <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M12.707 5.293a1 1 0 010 1.414L9.414 10l3.293 3.293a1 1 0 01-1.414 1.414l-4-4a1 1 0 010-1.414l4-4a1 1 0 011.414 0z" clipRule="evenodd" />
            </svg>
          </button>

          <span className="text-sm font-semibold text-gray-600 min-w-12 text-center">
            {currentIndex + 1} / {allGlasses.length}
          </span>

          <button
            onClick={handleNext}
            disabled={!hasNext}
            className={`
              p-3 rounded-lg transition-all duration-200
              ${hasNext
                ? 'bg-gold hover:bg-gold/90 text-dark shadow-md-premium hover:shadow-lg-premium cursor-pointer'
                : 'bg-gray-300 text-gray-600 cursor-not-allowed opacity-50'
              }
            `}
          >
            <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M7.293 14.707a1 1 0 010-1.414L10.586 10 7.293 6.707a1 1 0 011.414-1.414l4 4a1 1 0 010 1.414l-4 4a1 1 0 01-1.414 0z" clipRule="evenodd" />
            </svg>
          </button>
        </div>
      </div>

      {/* RIGHT COLUMN - Details + Try On Button */}
      <div className="w-1/2 border-l border-border-light p-8 overflow-y-auto bg-light-bg flex flex-col justify-center">
        {/* Name */}
        <h2 className="text-4xl font-bold text-dark mb-3">
          {selectedGlassesData.name}
        </h2>

        {/* Price */}
        <p className="text-3xl font-bold text-gold mb-8">
          {selectedGlassesData.price}
        </p>

        {/* Description */}
        <p className="text-base text-gray-700 mb-8 leading-relaxed">
          {selectedGlassesData.description}
        </p>

        {/* Tags */}
        <div className="flex flex-wrap gap-2 mb-10">
          {selectedGlassesData.tags && selectedGlassesData.tags.map((tag) => (
            <span
              key={tag}
              className="px-3 py-1 bg-gold/10 border border-gold/30 text-gold text-sm font-semibold rounded-full"
            >
              {tag}
            </span>
          ))}
        </div>

        {/* Try On Button */}
        <button
          onClick={handleTryOn}
          disabled={loading}
          className={`
            w-full font-bold py-4 px-6 rounded-lg transition-all duration-200
            flex items-center justify-center gap-2 shadow-md-premium text-lg
            ${loading
              ? 'bg-gray-400 text-gray-600 cursor-not-allowed opacity-70'
              : 'bg-gradient-to-r from-navy to-charcoal hover:from-charcoal hover:to-dark text-white hover:shadow-lg-premium hover:scale-105 active:scale-95 cursor-pointer'
            }
            mb-4
          `}
        >
          {loading ? (
            <>
              <div className="inline-block">
                <svg className="animate-spin h-5 w-5" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
              </div>
              Processing...
            </>
          ) : (
            <>
              <span>✨</span>
              Try On These Glasses
            </>
          )}
        </button>

        {/* Back Button */}
        <button
          onClick={() => goToPage(1)}
          className="
            w-full text-gold hover:text-gold/80 font-semibold py-3 px-4
            transition-colors duration-200 text-center border border-gold/20 rounded-lg hover:bg-gold/5
          "
        >
          ← Back to Browse
        </button>
      </div>
    </div>
  )
}
