import { SessionProvider } from './contexts/SessionContext'
import Header from './components/Header'
import UploadPage from './pages/UploadPage'
import GlassesDetailPage from './pages/GlassesDetailPage'
import TryOnResultPage from './pages/TryOnResultPage'
import { useSession } from './contexts/SessionContext'
import LoadingSpinner from './components/LoadingSpinner'

function AppContent() {
  const { currentPage, error } = useSession()

  return (
    <div className="bg-light-bg flex flex-col h-full w-full overflow-hidden">
      <Header />
      
      <main className="flex-1 overflow-hidden min-h-0">
        {/* Error Message - Full Width */}
        {error && (
          <div className="absolute top-20 left-0 right-0 mx-4 md:mx-8 z-50 p-4 md:p-6 bg-red-50 border border-red-200 rounded-premium text-red-700 shadow-sm-premium">
            <p className="font-semibold">⚠️ Error</p>
            <p className="text-sm mt-1">{error}</p>
          </div>
        )}

        {/* Page Routing */}
        <div className="w-full h-full overflow-hidden">
          {currentPage === 1 && <UploadPage />}
          {currentPage === 2 && <GlassesDetailPage />}
          {currentPage === 3 && <TryOnResultPage />}
        </div>
      </main>
    </div>
  )
}

function App() {
  return (
    <SessionProvider>
      <AppContent />
    </SessionProvider>
  )
}

export default App


