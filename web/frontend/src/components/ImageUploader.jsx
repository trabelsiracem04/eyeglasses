import { useRef, useState } from 'react'

export default function ImageUploader({ onImageSelected, preview, accept = 'image/*' }) {
  const fileInputRef = useRef(null)
  const [dragActive, setDragActive] = useState(false)

  const handleFileSelect = (file) => {
    if (file && file.type.startsWith('image/')) {
      onImageSelected(file)
    }
  }

  const handleChange = (e) => {
    if (e.target.files?.[0]) {
      handleFileSelect(e.target.files[0])
    }
  }

  const handleDrag = (e) => {
    e.preventDefault()
    e.stopPropagation()
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true)
    } else if (e.type === 'dragleave') {
      setDragActive(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    e.stopPropagation()
    setDragActive(false)
    
    if (e.dataTransfer.files?.[0]) {
      handleFileSelect(e.dataTransfer.files[0])
    }
  }

  return (
    <div className="w-full">
      {/* Preview */}
      {preview ? (
        <div className="relative rounded-premium overflow-hidden mb-4 bg-white border border-border">
          <img
            src={preview}
            alt="Preview"
            className="w-full h-auto max-h-96 object-contain"
          />
          <button
            onClick={() => {
              fileInputRef.current?.click()
            }}
            className="
              absolute top-4 right-4 px-4 py-2 rounded-premium
              bg-bg-dark text-text-on-dark font-jost font-medium hover:bg-bg-dark-hover
              transition-colors duration-200
            "
            title="Change image"
          >
            Change
          </button>
        </div>
      ) : (
        /* Drag & Drop Zone */
        <div
          onDragEnter={handleDrag}
          onDragLeave={handleDrag}
          onDragOver={handleDrag}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`
            w-full p-12 rounded-premium border-2 border-dashed
            transition-colors duration-200 cursor-pointer
            flex flex-col items-center justify-center gap-3
            ${dragActive
              ? 'border-accent bg-bg-secondary'
              : 'border-border-strong bg-white hover:border-accent'
            }
          `}
        >
          <svg viewBox="0 0 24 24" className="w-10 h-10 text-text-muted" fill="none" stroke="currentColor" strokeWidth="1.4">
            <path d="M4 7h3l1.2-2h7.6L17 7h3v11H4z" />
            <circle cx="12" cy="13" r="3.5" />
          </svg>
          <div className="text-center">
            <p className="font-jost font-light text-text-secondary mb-1 text-base">
              Drop your photo here or click to browse
            </p>
            <p className="text-text-muted text-sm font-jost font-light">
              Supports JPG, PNG, WebP up to 10MB
            </p>
          </div>
        </div>
      )}

      {/* Hidden File Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept={accept}
        onChange={handleChange}
        className="hidden"
      />
    </div>
  )
}
