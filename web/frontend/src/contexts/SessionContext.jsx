import { createContext, useState, useCallback, useContext } from 'react'

export const SessionContext = createContext()

export function useSession() {
  const context = useContext(SessionContext)
  if (!context) {
    throw new Error('useSession must be used within SessionProvider')
  }
  return context
}

export function SessionProvider({ children }) {
  const [currentPage, setCurrentPage] = useState(1)
  const [uploadedPhoto, setUploadedPhoto] = useState(null)
  const [uploadedPhotoPreview, setUploadedPhotoPreview] = useState(null)
  const [selectedGlassesId, setSelectedGlassesId] = useState(null)
  const [selectedGlassesData, setSelectedGlassesData] = useState(null)
  const [allGlasses, setAllGlasses] = useState([])
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Handle photo upload
  const uploadPhoto = useCallback((file) => {
    setUploadedPhoto(file)
    
    // Create preview
    const reader = new FileReader()
    reader.onloadend = () => {
      setUploadedPhotoPreview(reader.result)
    }
    reader.readAsDataURL(file)

    // Reset glasses selection when new photo is uploaded
    setSelectedGlassesId(null)
    setSelectedGlassesData(null)
    setResult(null)
    setCurrentPage(1)
    setError(null)
  }, [])

  // Select glasses and navigate to Page 2
  const selectGlasses = useCallback((glassesId, glassesData) => {
    setSelectedGlassesId(glassesId)
    setSelectedGlassesData(glassesData)
    setCurrentPage(2)
    setError(null)
  }, [])

  // Navigate to specific page
  const goToPage = useCallback((pageNumber) => {
    setCurrentPage(pageNumber)
    setError(null)
  }, [])

  // Set result and go to Page 3
  const setResultAndGo = useCallback((resultData) => {
    setResult(resultData)
    setCurrentPage(3)
    setLoading(false)
  }, [])

  // Reset everything
  const resetSession = useCallback(() => {
    setCurrentPage(1)
    setUploadedPhoto(null)
    setUploadedPhotoPreview(null)
    setSelectedGlassesId(null)
    setSelectedGlassesData(null)
    setResult(null)
    setLoading(false)
    setError(null)
  }, [])

  const value = {
    // State
    currentPage,
    uploadedPhoto,
    uploadedPhotoPreview,
    selectedGlassesId,
    selectedGlassesData,
    allGlasses,
    result,
    loading,
    error,

    // Actions
    uploadPhoto,
    selectGlasses,
    goToPage,
    setResultAndGo,
    resetSession,
    setAllGlasses,
    setLoading,
    setError,
  }

  return (
    <SessionContext.Provider value={value}>
      {children}
    </SessionContext.Provider>
  )
}
