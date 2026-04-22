import { useParams, useNavigate } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { useApp } from '../contexts/AppContext'
import api from '../api/client'
import ImageUploader from '../components/ImageUploader'
import CameraCapture from '../components/CameraCapture'
import LoadingOverlay from '../components/LoadingOverlay'

export default function TryOnPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const { uploadedImagePreview, uploadPhoto, setLoading, setError, loading, error, selectedGlasses, selectGlassesStyle, allGlasses } = useApp()
  const [glasses, setGlasses] = useState(null)
  const [progress, setProgress] = useState(0)
  const [inputMode, setInputMode] = useState('upload') // 'upload' or 'camera'

  useEffect(() => {
    const fetchGlasses = async () => {
      try {
        let glassesData = allGlasses.find(g => g.id === id)
        
        if (!glassesData) {
          glassesData = await api.getGlassesById(id)
        }
        
        if (!glassesData) {
          setError('Glasses not found')
          return
        }
        
        setGlasses(glassesData)
        selectGlassesStyle(glassesData)
      } catch (err) {
        setError(err.message || 'Failed to load glasses')
      }
    }

    if (!glasses) {
      fetchGlasses()
    }
  }, [id])

  const handleImageUpload = async (file) => {
    try {
      setLoading(true)
      setError(null)
      setProgress(10)
      
      // Create preview immediately for later use
      const beforeImagePreview = await new Promise((resolve) => {
        const reader = new FileReader()
        reader.onloadend = () => {
          resolve(reader.result)
        }
        reader.readAsDataURL(file)
      })
      
      uploadPhoto(file)
      setProgress(25)
      
      // Call API to try on glasses
      const result = await api.tryOnGlasses(file, id)
      console.log('[DEBUG TryOnPage] API Result:', result)
      setProgress(90)
      
      if (!result.success) {
        console.log('[DEBUG TryOnPage] API returned success=false:', result.detail)
        setError(result.detail || 'Failed to apply glasses')
        setProgress(0)
        setLoading(false)
        return
      }

      console.log('[DEBUG TryOnPage] Navigating to result with:', {
        resultImage: result.image_base64 ? 'present' : 'missing',
        beforeImage: beforeImagePreview ? 'present' : 'missing',
        glassesName: glasses?.name
      })

      // Navigate to result page with the result
      setTimeout(() => {
        navigate(`/result`, { 
          state: { 
            resultImage: result.image_base64, 
            beforeImage: beforeImagePreview, 
            glasses 
          } 
        })
      }, 300)
      
      setProgress(100)
    } catch (err) {
      console.error('[ERROR TryOnPage] Exception during try-on:', err)
      const errorMsg = err.message || 'Error processing image'
      console.log('[ERROR TryOnPage] Setting error:', errorMsg)
      setError(errorMsg)
      setProgress(0)
      setLoading(false)
    }
  }

  if (!glasses) {
    return <LoadingOverlay isVisible={true} message="Loading glasses..." />
  }

  return (
    <div className="min-h-screen bg-bg-primary py-12 md:py-20">
      <LoadingOverlay isVisible={loading} message="Applying glasses..." progress={progress} />

      <div className="max-w-container mx-auto px-6 md:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-10">
           {/* Left: Image Input Section */}
           <div className="space-y-6">
             <div>
               <h1 className="font-cormorant text-[42px] md:text-[56px] font-medium text-text-primary mb-2 leading-none">
                 {inputMode === 'upload' ? 'Upload Your Photo' : 'Take a Photo'}
               </h1>
               <p className="font-jost font-light text-text-secondary text-base">
                 {inputMode === 'upload' 
                   ? 'Upload a clear photo of your face. Make sure your face is well-lit and looking straight at the camera.'
                   : 'Take a clear selfie using your device camera. Make sure your face is well-lit and looking straight at the camera.'
                 }
               </p>
             </div>

             {/* Mode Toggle Buttons */}
             <div className="flex gap-3">
               <button
                 onClick={() => setInputMode('upload')}
                 className={`flex-1 py-3 px-4 rounded-premium border font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200 ${
                   inputMode === 'upload'
                     ? 'bg-bg-dark text-text-on-dark border-bg-dark'
                     : 'bg-bg-primary text-text-primary border-border-strong hover:bg-bg-dark hover:text-text-on-dark'
                 }`}
               >
                 ↑ Upload Photo
               </button>
               <button
                 onClick={() => setInputMode('camera')}
                 className={`flex-1 py-3 px-4 rounded-premium border font-jost font-medium text-sm uppercase tracking-[0.08em] transition-colors duration-200 ${
                   inputMode === 'camera'
                     ? 'bg-bg-dark text-text-on-dark border-bg-dark'
                     : 'bg-bg-primary text-text-primary border-border-strong hover:bg-bg-dark hover:text-text-on-dark'
                 }`}
               >
                 📷 Take Photo
               </button>
             </div>

             {error && (
               <div className="bg-white border border-border-strong rounded-premium p-4 text-text-primary">
                 <p className="font-jost font-medium mb-1">Error</p>
                 <p className="text-sm text-text-secondary font-jost font-light">{error}</p>
               </div>
             )}

             {/* Upload Mode */}
             {inputMode === 'upload' && (
               <>
                 <ImageUploader
                   onImageSelected={handleImageUpload}
                   preview={uploadedImagePreview}
                 />

                 {uploadedImagePreview && (
                   <div className="space-y-3 pt-4 border-t border-border">
                     <p className="text-text-muted text-[12px] font-jost font-medium uppercase tracking-[0.08em]">Tips for best results</p>
                     <ul className="space-y-2 text-text-secondary text-sm font-jost font-light">
                       <li>✓ Face clearly visible in center of photo</li>
                       <li>✓ Good lighting from the front</li>
                       <li>✓ Looking straight at camera</li>
                       <li>✓ No filters or excessive makeup</li>
                     </ul>
                   </div>
                 )}
               </>
             )}

             {/* Camera Mode */}
             {inputMode === 'camera' && (
               <>
                 <CameraCapture
                   onImageCapture={handleImageUpload}
                   onError={setError}
                 />

                 <div className="space-y-3 pt-4 border-t border-border">
                   <p className="text-text-muted text-[12px] font-jost font-medium uppercase tracking-[0.08em]">Tips for best results</p>
                   <ul className="space-y-2 text-text-secondary text-sm font-jost font-light">
                     <li>✓ Face clearly visible in center of frame</li>
                     <li>✓ Good lighting from the front</li>
                     <li>✓ Looking straight at camera</li>
                     <li>✓ Steady hand when capturing</li>
                   </ul>
                 </div>
               </>
             )}
           </div>

          {/* Right: Glasses Preview */}
          <div className="rounded-premium overflow-hidden bg-white border border-border p-8 flex flex-col shadow-sm-warm">
            <p className="text-text-muted text-[12px] font-jost font-medium mb-4 uppercase tracking-[0.08em]">
              Selected Style
            </p>
            
            <div className="flex-1 flex items-center justify-center min-h-80">
              {glasses.image_url ? (
                <img
                  src={glasses.image_url}
                  alt={glasses.name}
                  className="max-w-full max-h-80 object-contain"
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

            <div className="mt-8 pt-6 border-t border-border space-y-2">
              <h3 className="font-cormorant text-3xl font-medium text-text-primary">
                {glasses.name}
              </h3>
              <p className="text-text-secondary text-sm mb-4 font-jost font-light leading-relaxed">
                {glasses.description}
              </p>
              <p className="font-jost text-2xl font-medium text-accent">
                ${glasses.price}
              </p>
            </div>
          </div>
        </div>

        {/* Navigation */}
        <div className="flex gap-4 mt-8 justify-center flex-wrap">
          <button
            onClick={() => navigate(`/glasses/${id}`)}
            className="px-6 py-3 rounded-premium border border-border-strong bg-bg-primary text-text-primary hover:bg-bg-dark hover:text-text-on-dark transition-colors duration-200"
          >
            ← Back to Details
          </button>
          <button
            onClick={() => navigate('/glasses')}
            className="px-6 py-3 rounded-premium border border-border-strong bg-bg-primary text-text-primary hover:bg-bg-dark hover:text-text-on-dark transition-colors duration-200"
          >
            Back to Catalog
          </button>
        </div>
      </div>
    </div>
  )
}
