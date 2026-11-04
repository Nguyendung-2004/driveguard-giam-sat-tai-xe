import { meApi } from '../../api/me'
import useAsync from '../../hooks/useAsync'
import useQueryFilters from '../../hooks/useQueryFilters'
import { usePageTitle } from '../../context/PageTitleContext'
import { useMeta } from '../../context/MetaContext'
import Card from '../../components/ui/Card'
import Select, { toOptions } from '../../components/ui/Select'
import Pagination from '../../components/ui/Pagination'
import EventsTable from '../../components/EventsTable'
import { FilterBar } from '../../components/SearchInput'
import { formatNumber } from '../../utils/format'

const DEFAULTS = { event_type: '', level: '', page: 1, size: 20 }

export default function MyEventsPage() {
  usePageTitle('Sự kiện của tôi')
  const { meta } = useMeta()
  const [filters, setFilters, resetFilters, activeCount] = useQueryFilters(DEFAULTS)
  const result = useAsync(() => meApi.events(filters), [JSON.stringify(filters)])
  const page = result.data
  return (
    <Card flush>
      <FilterBar onReset={resetFilters} activeCount={activeCount}>
        <Select
          label="Loại sự kiện"
          fieldClassName="sm:w-56"
          placeholder="Tất cả loại"
          options={toOptions(meta.event_types)}
          value={filters.event_type}
          onChange={(event) => setFilters({ event_type: event.target.value })}
        />
        <Select
          label="Mức"
          fieldClassName="sm:w-44"
          placeholder="Tất cả mức"
          options={Object.entries(meta.levels || {}).map(([value, label]) => ({ value, label: `M${value} · ${label}` }))}
          value={filters.level}
          onChange={(event) => setFilters({ level: event.target.value })}
        />
      </FilterBar>
      <div className="px-4 py-2.5 text-[13px] text-slate tabular">{page ? `${formatNumber(page.total, 0)} sự kiện` : ' '}</div>
      <div className="border-t border-line">
        <EventsTable rows={page?.items} loading={result.loading} error={result.error} hide={['driver']} hrefFor={(event) => `/cua-toi/su-kien/${event.id}`} />
      </div>
      {page && page.total > 0 ? <Pagination page={filters.page} size={filters.size} total={page.total} onChange={(next) => setFilters({ page: next })} /> : null}
    </Card>
  )
}
