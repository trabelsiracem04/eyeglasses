import { createContext, useState, useCallback, useContext } from 'react'

export const AppContext = createContext()

export function useApp() {
  const context = useContext(AppContext)
  if (!context) {
    throw new Error('useApp must be used within AppProvider')
  }
  return context
}

export function AppProvider({ children }) {
  // Catalog state
  const [allGlasses, setAllGlasses] = useState([])
  const [selectedGlasses, setSelectedGlasses] = useState(null)
  
  // Try-on state
  const [uploadedImage, setUploadedImage] = useState(null)
  const [uploadedImagePreview, setUploadedImagePreview] = useState(null)
  
  // Result state
  const [resultImage, setResultImage] = useState(null)
  
  // Loading and error
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Handle photo upload
  const uploadPhoto = useCallback((file) => {
    if (!file) return
    
    setUploadedImage(file)
    setError(null)
    
    // Create preview
    const reader = new FileReader()
    reader.onloadend = () => {
      setUploadedImagePreview(reader.result)
    }
    reader.readAsDataURL(file)
  }, [])

  // Select glasses style
  const selectGlassesStyle = useCallback((glassesData) => {
    setSelectedGlasses(glassesData)
    setError(null)
  }, [])

  // Set result image
  const setResult = useCallback((imageData) => {
    setResultImage(imageData)
    setLoading(false)
  }, [])

  // Reset entire app state
  const resetAll = useCallback(() => {
    setAllGlasses([])
    setSelectedGlasses(null)
    setUploadedImage(null)
    setUploadedImagePreview(null)
    setResultImage(null)
    setLoading(false)
    setError(null)
  }, [])

  // Clear try-on data
  const clearTryOn = useCallback(() => {
    setUploadedImage(null)
    setUploadedImagePreview(null)
    setResultImage(null)
    setError(null)
  }, [])

  const value = {
    // Catalog
    allGlasses,
    setAllGlasses,
    selectedGlasses,
    selectGlassesStyle,
    
    // Try-on
    uploadedImage,
    uploadedImagePreview,
    uploadPhoto,
    
    // Result
    resultImage,
    setResult,
    
    // Loading and error
    loading,
    setLoading,
    error,
    setError,
    
    // Actions
    resetAll,
    clearTryOn,
  }

  return (
    <AppContext.Provider value={value}>
      {children}
    </AppContext.Provider>
  )
}
