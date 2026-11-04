import { meApi } from '../../api/me'
import useAsync from '../../hooks/useAsync'
import useQueryFilters from '../../hooks/useQueryFilters'
import { usePageTitle } from '../../context/PageTitleContext'
import Card from '../../components/ui/Card'
import Pagination from '../../components/ui/Pagination'
import TripsTable from '../../components/TripsTable'
import { formatNumber } from '../../utils/format'

const DEFAULTS = { page: 1, size: 20 }

export default function MyTripsPage() {
  usePageTitle('Hành trình của tôi')
  const [filters, setFilters] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => meApi.trips(filters), [JSON.stringify(filters)])
  const page = result.data
  return (
    <Card flush>
      <div className="border-b border-line px-4 py-3 text-[13px] text-slate tabular">{page ? `${formatNumber(page.total, 0)} hành trình` : 'Đang tải'}</div>
      <TripsTable rows={page?.items} loading={result.loading} error={result.error} hide={['driver']} hrefFor={(trip) => `/cua-toi/hanh-trinh/${trip.id}`} />
      {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
    </Card>
  )
}
