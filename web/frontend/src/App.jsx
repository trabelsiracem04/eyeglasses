import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom'
import { AppProvider } from './contexts/AppContext'
import Header from './components/Header'

// Pages
import CatalogPage from './pages/CatalogPage'
import DetailsPage from './pages/DetailsPage'
import TryOnPage from './pages/TryOnPage'
import ResultPage from './pages/ResultPage'

function AppContent() {
  return (
    <div className="bg-bg-primary flex flex-col min-h-screen w-full">
      <Header />
      
      <main className="flex-1 overflow-auto">
        <Routes>
          {/* Catalog page - browse all glasses */}
          <Route path="/glasses" element={<CatalogPage />} />
          
          {/* Details page - view single glasses with try-on button */}
          <Route path="/glasses/:id" element={<DetailsPage />} />
          
          {/* Try-on page - upload photo and preview */}
          <Route path="/try-on/:id" element={<TryOnPage />} />
          
          {/* Result page - before/after slider and download */}
          <Route path="/result" element={<ResultPage />} />
          
          {/* Redirect to catalog */}
          <Route path="/" element={<Navigate to="/glasses" replace />} />
        </Routes>
      </main>
    </div>
  )
}

function App() {
  return (
    <Router>
      <AppProvider>
        <AppContent />
      </AppProvider>
    </Router>
  )
}

export default App

