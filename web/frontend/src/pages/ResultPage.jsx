import { useLocation, useNavigate } from 'react-router-dom'
import { useState } from 'react'
import BeforeAfterSlider from '../components/BeforeAfterSlider'
import { useApp } from '../contexts/AppContext'

export default function ResultPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const { selectedGlasses, clearTryOn } = useApp()
  const [downloadFormat, setDownloadFormat] = useState('png')

  const resultImage = location.state?.resultImage
  const beforeImage = location.state?.beforeImage
  const glasses = location.state?.glasses || selectedGlasses

  console.log('[DEBUG ResultPage] location.state:', location.state)
  console.log('[DEBUG ResultPage] resultImage:', resultImage ? 'present' : 'missing')
  console.log('[DEBUG ResultPage] beforeImage:', beforeImage ? 'present' : 'missing')
  console.log('[DEBUG ResultPage] glasses:', glasses)

  if (!resultImage || !beforeImage) {
    return (
      <div className="min-h-screen bg-bg-primary flex items-center justify-center">
        <div className="text-center">
          <p className="text-text-secondary text-lg mb-6 font-jost font-light">No result to display</p>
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

  const handleDownload = async () => {
    try {
      // Convert base64 to blob
      const base64Data = resultImage.replace(/^data:image\/\w+;base64,/, '')
      const binaryString = atob(base64Data)
      const bytes = new Uint8Array(binaryString.length)
      
      for (let i = 0; i < binaryString.length; i++) {
        bytes[i] = binaryString.charCodeAt(i)
      }
      
      const blob = new Blob([bytes], { type: `image/${downloadFormat}` })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `virtuglasses-result-${new Date().getTime()}.${downloadFormat}`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
    } catch (error) {
      console.error('Download error:', error)
    }
  }

  const handleTryAnother = () => {
    clearTryOn()
    navigate('/glasses')
  }

  return (
    <div className="min-h-screen bg-bg-primary py-12 md:py-20">
      <div className="max-w-container mx-auto px-6 md:px-8">
        {/* Header */}
        <div className="text-center mb-12">
          <h1 className="font-cormorant text-[42px] md:text-[56px] font-medium text-text-primary mb-4 leading-none">
            Perfect Fit
          </h1>
          <p className="text-text-secondary text-base md:text-lg max-w-2xl mx-auto font-jost font-light">
            Drag the slider below to see how {glasses?.name} looks on you. Swipe left and right to compare.
          </p>
        </div>

        {/* Before/After Slider */}
        <div className="mb-12 aspect-video max-w-4xl mx-auto">
          <BeforeAfterSlider
            beforeImage={beforeImage}
            afterImage={resultImage}
          />
        </div>

        {/* Actions */}
        <div className="max-w-2xl mx-auto space-y-6">
          {/* Download Section */}
          <div className="rounded-premium bg-white border border-border p-6">
            <p className="text-text-muted text-[12px] font-jost font-medium mb-4 uppercase tracking-[0.08em]">Save your look</p>
            
            <div className="flex flex-col md:flex-row gap-4">
              <select
                value={downloadFormat}
                onChange={(e) => setDownloadFormat(e.target.value)}
                className="
                  flex-1 px-4 py-3 rounded-premium
                  bg-bg-primary border border-border text-text-primary
                  font-jost font-normal focus:outline-none focus:border-border-strong
                "
              >
                <option value="png">PNG (High Quality)</option>
                <option value="jpg">JPG (Smaller Size)</option>
                <option value="webp">WebP (Best Compression)</option>
              </select>
              
              <button
                onClick={handleDownload}
                className="
                  flex-1 md:flex-[0.5] py-3 px-6 rounded-[2px]
                  bg-bg-dark hover:bg-bg-dark-hover text-text-on-dark font-jost font-medium
                  uppercase tracking-[0.08em] transition-colors duration-200
                "
              >
                Download
              </button>
            </div>
          </div>

          {/* Product Info */}
          <div className="rounded-premium bg-white border border-border p-6">
            <p className="text-text-muted text-[12px] font-jost font-medium mb-3 uppercase tracking-[0.08em]">Your selection</p>
            
            <div className="flex items-center justify-between mb-4 pb-4 border-b border-border">
              <div>
                <h3 className="font-cormorant text-text-primary text-[30px] font-medium leading-none">
                  {glasses?.name}
                </h3>
                <p className="text-text-muted text-sm font-jost font-light mt-1">
                  {glasses?.category}
                </p>
              </div>
              <div className="text-right">
                <p className="font-jost text-accent text-2xl font-medium">
                  ${glasses?.price}
                </p>
              </div>
            </div>

            <p className="text-text-secondary text-sm mb-4 font-jost font-light leading-relaxed">
              {glasses?.description}
            </p>

            <div className="space-y-2">
              <p className="text-text-muted text-[12px] font-jost font-medium uppercase tracking-[0.08em] mb-2">Features</p>
              <div className="flex flex-wrap gap-2">
                {glasses?.features && glasses.features.map((feature, i) => (
                  <span key={i} className="text-xs bg-bg-secondary text-text-secondary px-3 py-1 rounded-[2px] font-jost font-light">
                    {feature}
                  </span>
                ))}
              </div>
            </div>
          </div>

          {/* Navigation Buttons */}
          <div className="flex gap-4 flex-col md:flex-row">
            <button
              onClick={() => navigate(`/glasses/${glasses?.id}`)}
              className="
                flex-1 py-3 px-6 rounded-premium
                border border-border-strong bg-bg-primary text-text-primary font-jost font-medium
                uppercase tracking-[0.08em] hover:bg-bg-dark hover:text-text-on-dark
                transition-colors duration-200
              "
            >
              View Details
            </button>

            <button
              onClick={handleTryAnother}
              className="
                flex-1 py-3 px-0 border-0 bg-transparent
                text-accent hover:text-accent-hover underline underline-offset-4
                font-jost font-medium normal-case tracking-normal
              "
            >
              Try Another Style
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
