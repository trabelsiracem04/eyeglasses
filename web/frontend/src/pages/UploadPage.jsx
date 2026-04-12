import { useContext, useEffect } from 'react'
import { SessionContext } from '../contexts/SessionContext'
import PhotoUploader from '../components/PhotoUploader'
import GlassesGrid from '../components/GlassesGrid'

export default function UploadPage() {
  const { uploadedPhoto, uploadPhoto, selectGlasses, allGlasses, setAllGlasses } = useContext(SessionContext)

  // Load glasses metadata
  useEffect(() => {
    const loadGlasses = async () => {
      try {
        const response = await fetch('http://localhost:8000/api/glasses')
        const data = await response.json()
        if (data.success && data.data) {
          setAllGlasses(data.data)
        }
      } catch (err) {
        console.error('Error loading glasses:', err)
      }
    }
    loadGlasses()
  }, [setAllGlasses])

  const handlePhotoUpload = (file) => {
    uploadPhoto(file)
  }

  const handleGlassesSelect = (glassesId) => {
    const selectedGlasses = allGlasses.find(g => g.id === glassesId)
    selectGlasses(glassesId, selectedGlasses)
  }

  return (
    <div className="w-full h-full flex">
      {/* LEFT COLUMN - Upload Zone (50% width, full height) */}
      <div className="w-1/2 h-full border-r border-border-light bg-white flex flex-col overflow-hidden">
        <div className="flex-1 p-8 flex flex-col">
          <h2 className="text-dark font-medium mb-4" style={{ fontSize: '18px' }}>📸 Upload Photo</h2>
          <div className="flex-1 flex flex-col">
            <PhotoUploader onPhotoUpload={handlePhotoUpload} />
          </div>
        </div>
      </div>

      {/* RIGHT COLUMN - Glasses Grid (50% width, full height) */}
      <div className="w-1/2 h-full overflow-y-auto bg-light-bg">
        <div style={{ padding: '20px' }} className="flex flex-col">
          <div className="mb-6">
            <h2 className="text-dark font-medium flex items-center gap-2" style={{ fontSize: '18px' }}>
              <span>👓</span>
              Select Your Style
            </h2>
          </div>

          {uploadedPhoto ? (
            // Grid enabled when photo uploaded
            <div className="grid grid-cols-2" style={{ gap: '12px' }}>
              {allGlasses.map((glasses) => (
                <button
                  key={glasses.id}
                  onClick={() => handleGlassesSelect(glasses.id)}
                  className={`
                    group transition-all duration-200
                    flex flex-col items-center justify-center gap-4
                    bg-white hover:shadow-lg-premium
                    cursor-pointer hover:scale-105
                  `}
                  style={{
                    border: '1.5px solid #e0e0e0',
                    minHeight: '140px',
                    padding: '24px',
                    borderRadius: '8px'
                  }}
                >
                  <div className="bg-light-bg rounded-lg flex items-center justify-center overflow-hidden" style={{ width: '100px', height: '50px' }}>
                    {glasses.image_url ? (
                      <img
                        src={glasses.image_url}
                        alt={glasses.name}
                        className="h-full w-full object-contain"
                      />
                    ) : (
                      <div className="text-gray-400 text-6xl">👓</div>
                    )}
                  </div>
                  
                  <p className="text-center line-clamp-2 text-dark group-hover:text-gold transition-colors w-full font-medium" style={{ fontSize: '15px' }}>
                    {glasses.name}
                  </p>
                </button>
              ))}
            </div>
          ) : (
            // Grid disabled when no photo
            <div className="space-y-4">
              <div className="p-6 bg-gray-100 rounded-premium text-center opacity-50 cursor-not-allowed">
                <p className="text-gray-600 font-medium">Upload a photo first to select glasses</p>
              </div>
              
              <div className="grid grid-cols-2 opacity-40 pointer-events-none" style={{ gap: '12px' }}>
                {[...Array(6)].map((_, i) => (
                  <div
                    key={i}
                    className="bg-white flex flex-col items-center justify-center gap-4"
                    style={{
                      border: '1.5px solid #e0e0e0',
                      minHeight: '140px',
                      padding: '24px',
                      borderRadius: '8px'
                    }}
                  >
                    <div className="bg-light-bg rounded-lg" style={{ width: '100px', height: '50px' }}></div>
                    <div className="h-2 bg-gray-200 rounded w-16"></div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
