import { useContext } from 'react'
import { SessionContext } from '../contexts/SessionContext'
import BeforeAfterSlider from '../components/BeforeAfterSlider'

export default function TryOnResultPage() {
  const { result, uploadedPhotoPreview, selectedGlassesData, goToPage } = useContext(SessionContext)

  const handleDownload = () => {
    if (!result.image_base64) return

    const link = document.createElement('a')
    link.href = result.image_base64
    link.download = `glasses-tryon-${selectedGlassesData.name.replace(/\s+/g, '-').toLowerCase()}-${Date.now()}.jpg`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  return (
    <div className="w-full h-full flex overflow-hidden">
      {/* LEFT COLUMN - Before/After Slider */}
      <div className="w-3/5 h-full border-r border-border-light overflow-hidden bg-dark flex flex-col">
        <div className="flex-1 min-h-0 rounded-premium-lg overflow-hidden shadow-lg-premium">
          {uploadedPhotoPreview && result.image_base64 ? (
            <BeforeAfterSlider
              beforeImage={uploadedPhotoPreview}
              afterImage={result.image_base64}
            />
          ) : (
            <div className="w-full h-full bg-gray-100 flex items-center justify-center">
              <p className="text-gray-600">Unable to load images</p>
            </div>
          )}
        </div>
      </div>

      {/* RIGHT COLUMN - Metadata & Actions */}
      <div className="w-2/5 h-full p-8 overflow-y-auto bg-light-bg flex flex-col justify-between">
        {/* Header & Results */}
        <div className="space-y-6">
          <div>
            <h2 className="text-dark font-medium mb-2 flex items-center gap-3" style={{ fontSize: '18px' }}>
              <span>✨</span>
              Your Try-On Result
            </h2>
            <p className="text-gray-600" style={{ fontSize: '16px' }}>
              {selectedGlassesData.name} • Drag the slider to compare
            </p>
          </div>

          {/* Metadata */}
          <div className="bg-gradient-to-br from-gold/5 to-gold/10 border border-gold/20 rounded-premium p-6 shadow-sm-premium">
            <h3 className="uppercase tracking-wide text-gold font-bold mb-4" style={{ fontSize: '12px' }}>
              Detection Results
            </h3>
            
            <div className="space-y-4">
              {result.eye_distance && (
                <div className="flex items-center justify-between">
                  <span className="text-gray-700 font-medium" style={{ fontSize: '16px' }}>Eye Distance</span>
                  <span className="text-dark font-bold" style={{ fontSize: '18px' }}>{result.eye_distance} <span className="text-gray-600" style={{ fontSize: '12px' }}>px</span></span>
                </div>
              )}
              
              <div className="flex items-center justify-between">
                <span className="text-gray-700 font-medium" style={{ fontSize: '16px' }}>Glasses Selected</span>
                <span className="text-gold font-bold" style={{ fontSize: '16px' }}>{selectedGlassesData.name}</span>
              </div>

              <div className="pt-4 border-t border-gold/20">
                <p className="text-green-700 bg-green-50 border border-green-200 rounded-lg p-3" style={{ fontSize: '14px' }}>
                  ✓ {result.message}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Actions */}
        <div className="space-y-3">
          {/* Download Button */}
          <button
            onClick={handleDownload}
            className="
              w-full bg-gradient-to-r from-navy to-charcoal hover:from-charcoal hover:to-dark
              text-white font-bold px-6 rounded-lg transition-all duration-200
              flex items-center justify-center gap-2 shadow-md-premium hover:shadow-lg-premium
              hover:scale-105 active:scale-95
            "
            style={{ padding: '16px 24px', fontSize: '16px' }}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
            </svg>
            Download Photo
          </button>

          {/* Back to Glasses Button */}
          <button
            onClick={() => goToPage(2)}
            className="
              w-full text-gold hover:text-gold/80 font-semibold
              transition-colors duration-200 text-center border border-gold/20 rounded-lg hover:bg-gold/5
            "
            style={{ padding: '12px 16px', fontSize: '16px' }}
          >
            ← Back to Glasses Details
          </button>

          {/* Try Different Glasses Link */}
          <button
            onClick={() => goToPage(1)}
            className="
              w-full text-gray-600 hover:text-gray-800 font-semibold
              transition-colors duration-200 text-center
            "
            style={{ padding: '12px 16px', fontSize: '16px' }}
          >
            Try Different Glasses
          </button>
        </div>
      </div>
    </div>
  )
}
