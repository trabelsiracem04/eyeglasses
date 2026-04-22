import { useEffect, useState } from 'react'
import { useApp } from '../contexts/AppContext'
import api from '../api/client'
import GlassesCard from '../components/GlassesCard'
import LoadingOverlay from '../components/LoadingOverlay'

export default function CatalogPage() {
  const { allGlasses, setAllGlasses, selectGlassesStyle, loading, setLoading, error, setError } = useApp()
  const [categories, setCategories] = useState([])
  const [selectedCategory, setSelectedCategory] = useState('All')

  useEffect(() => {
    const fetchGlasses = async () => {
      try {
        setLoading(true)
        const data = await api.getGlasses()
        setAllGlasses(data)
        
        // Extract unique categories
        const cats = ['All', ...new Set(data.map(g => g.category))]
        setCategories(cats)
        setLoading(false)
      } catch (err) {
        setError(err.message || 'Failed to load glasses')
        setLoading(false)
      }
    }

    if (!allGlasses.length) {
      fetchGlasses()
    }
  }, [])

  const filteredGlasses = selectedCategory === 'All'
    ? allGlasses
    : allGlasses.filter(g => g.category === selectedCategory)

  return (
    <div className="min-h-screen bg-bg-primary py-12 md:py-20">
      <LoadingOverlay isVisible={loading} message="Loading collection..." />

      {error && (
        <div className="max-w-container mx-auto px-6 mb-8">
          <div className="bg-white border border-border-strong rounded-premium p-4 text-text-primary">
            <p className="font-jost font-medium mb-1">Error</p>
            <p className="text-sm text-text-secondary font-jost font-light">{error}</p>
          </div>
        </div>
      )}

      <div className="max-w-container mx-auto px-6 md:px-8">
        {/* Hero Section */}
        <div className="mb-10 text-center">
          <h2 className="font-cormorant text-[42px] md:text-[56px] font-medium text-text-primary mb-4 leading-none">
            Explore Our Collection
          </h2>
          <p className="font-jost font-light text-text-secondary text-base md:text-lg max-w-[500px] mx-auto">
            Discover luxury eyewear styles crafted to perfection. From timeless classics to bold statements, find the perfect pair that reflects your unique personality.
          </p>
        </div>
        <div className="w-full h-px bg-border-strong mb-10"></div>

        {/* Category Filter */}
        <div className="mb-12 flex flex-wrap gap-2 justify-center">
          {categories.map((cat) => (
            <button
              key={cat}
              onClick={() => setSelectedCategory(cat)}
              className={`
                px-5 py-2 rounded-full border text-[11px] uppercase tracking-[0.08em] font-jost font-medium transition-colors duration-200
                ${selectedCategory === cat
                  ? 'bg-bg-dark border-bg-dark text-text-on-dark'
                  : 'bg-bg-primary border-border-strong text-text-primary hover:bg-bg-secondary'
                }
              `}
            >
              {cat}
            </button>
          ))}
        </div>

        {/* Glasses Grid */}
        {filteredGlasses.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-8 md:gap-10">
            {filteredGlasses.map((glasses) => (
              <GlassesCard
                key={glasses.id}
                glasses={glasses}
                onSelect={selectGlassesStyle}
              />
            ))}
          </div>
        ) : (
          <div className="text-center py-16">
            <p className="text-text-secondary text-lg font-jost font-light">
              {loading ? 'Loading glasses...' : 'No glasses found in this category'}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}
