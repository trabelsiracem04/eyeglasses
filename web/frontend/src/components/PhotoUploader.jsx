import { useState, useRef } from 'react'

export default function PhotoUploader({ onPhotoUpload }) {
  const [isDragActive, setIsDragActive] = useState(false)
  const [photoPreview, setPhotoPreview] = useState(null)
  const fileInputRef = useRef(null)

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setIsDragActive(true)
    } else if (e.type === 'dragleave') {
      setIsDragActive(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setIsDragActive(false)

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0]
      handleFile(file)
    }
  }

  const handleChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0]
      handleFile(file)
    }
  }

  const handleFile = (file) => {
    // Validate file type
    const validTypes = ['image/jpeg', 'image/png', 'image/webp']
    if (!validTypes.includes(file.type)) {
      alert('Please upload a JPG, PNG, or WebP image')
      return
    }

    // Validate file size (10MB max)
    if (file.size > 10 * 1024 * 1024) {
      alert('File size must be less than 10MB')
      return
    }

    // Create preview
    const reader = new FileReader()
    reader.onloadend = () => {
      setPhotoPreview(reader.result)
    }
    reader.readAsDataURL(file)

    onPhotoUpload(file)
  }

  const handleClick = () => {
    fileInputRef.current?.click()
  }

  const handleChange2 = () => {
    setPhotoPreview(null)
    fileInputRef.current?.click()
  }

  return (
    <section className="h-full flex flex-col">
      {photoPreview ? (
        // Show Preview - Fill entire container
        <div className="relative group flex-1 flex flex-col">
          <div className="flex-1 rounded-premium-lg overflow-hidden shadow-md-premium border border-border-light">
            <img
              src={photoPreview}
              alt="Uploaded preview"
              className="w-full h-full object-contain object-center"
              style={{
                imageOrientation: 'from-image',
                transformOrigin: 'center',
                maxWidth: '100%',
                maxHeight: '100%'
              }}
            />
          </div>
          
          {/* Change Photo Button */}
          <button
            onClick={handleChange2}
            className="absolute top-2 right-2 bg-gold hover:bg-gold/90 text-dark font-semibold py-1 px-3 rounded-lg shadow-md-premium opacity-0 group-hover:opacity-100 transition-opacity duration-200 text-sm z-10"
          >
            Change
          </button>
          
          {/* Success Badge */}
          <div className="absolute top-2 left-2 bg-green-500 text-white font-bold py-1 px-2 rounded-full text-xs flex items-center gap-1 shadow-md-premium">
            ✓
          </div>
        </div>
      ) : (
        // Upload Zone
        <div
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          onClick={handleClick}
          className={`
            border-2 border-dashed rounded-premium-lg text-center cursor-pointer
            transition-all duration-200 flex flex-col items-center justify-center
            ${isDragActive
              ? 'border-gold bg-gold/5 shadow-md-premium'
              : 'border-border-light bg-white hover:border-gold/50 hover:bg-gold/2 shadow-sm-premium'
            }
          `}
          style={{
            height: 'calc(100vh - 52px)'
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleChange}
            className="hidden"
          />

          <div className="flex flex-col items-center justify-center">
            {/* Camera Icon */}
            <svg
              className="w-12 h-12 text-gold/60 mb-3 transition-colors duration-200"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
              strokeWidth={1.5}
              style={{
                width: '48px',
                height: '48px'
              }}
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M13.19 8.688a4.5 4.5 0 014.472 4.472m0 0a4.5 4.5 0 01-8.944 0m17.972-4.596a8.25 8.25 0 11-16.5 0m15.482 9.696a5.25 5.25 0 11-10.5 0"
              />
            </svg>
            
            <p className="text-dark font-semibold" style={{ fontSize: '18px' }}>
              Drag photo here
            </p>
            <p className="text-gold/70 font-medium" style={{ fontSize: '14px' }}>
              or <span className="text-gold font-bold">click</span>
            </p>
          </div>
        </div>
      )}
    </section>
  )
}

