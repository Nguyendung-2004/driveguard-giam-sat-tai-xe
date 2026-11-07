import { createContext, useContext, useEffect, useState } from 'react'

const PageTitleContext = createContext({ title: '', setTitle: () => {} })

export function PageTitleProvider({ children }) {
  const [title, setTitle] = useState('')
  return <PageTitleContext.Provider value={{ title, setTitle }}>{children}</PageTitleContext.Provider>
}

export function usePageTitle(title) {
  const { setTitle } = useContext(PageTitleContext)
  useEffect(() => {
    setTitle(title)
    document.title = title ? `${title} — DriveGuard` : 'DriveGuard — Giám sát tài xế'
  }, [title, setTitle])
}

export function useCurrentPageTitle() {
  return useContext(PageTitleContext).title
}
