import { Link, useLocation } from 'react-router-dom'

export default function Header() {
  const location = useLocation()

  const navItems = [
    { path: '/glasses', label: 'Catalog' },
  ]

  return (
    <header className="bg-bg-dark sticky top-0 z-50 border-b border-[rgba(250,247,242,0.1)]">
      <div className="max-w-container mx-auto px-6 md:px-8 py-6">
        {/* Logo + Title */}
        <div className="flex items-center justify-between">
          <Link to="/glasses" className="no-underline hover:no-underline">
            <div>
              <h1 className="font-cormorant text-text-on-dark text-3xl md:text-4xl font-medium tracking-[0.15em] uppercase leading-none">
                VIRTUGLASS
              </h1>
              <p className="font-jost text-[11px] md:text-xs font-light text-[rgba(250,247,242,0.75)] mt-1 tracking-[0.04em]">
                Luxury Virtual Try-On
              </p>
            </div>
          </Link>

          {/* Navigation Links */}
          <nav className="flex items-center gap-8">
            {navItems.map((item) => (
              <Link
                key={item.path}
                to={item.path}
                className={`
                  no-underline hover:no-underline pb-1 text-sm font-jost font-normal transition-colors duration-200
                  ${location.pathname === item.path
                    ? 'text-text-on-dark border-b border-[rgba(250,247,242,0.8)]'
                    : 'text-[rgba(250,247,242,0.86)] hover:text-text-on-dark hover:border-b hover:border-[rgba(250,247,242,0.55)]'
                  }
                `}
              >
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      </div>
    </header>
  )
}

