import { useRef, useState } from 'react'
import { FileUp, FolderOpen, X } from 'lucide-react'
import { sortSliceFiles } from '../utils/sortSliceFiles'

interface UploadZoneProps {
  files: File[]
  onFilesSelected: (files: File[]) => void
  onInvalidFiles?: (names: string[]) => void
  disabled?: boolean
}

export function UploadZone({ files, onFilesSelected, onInvalidFiles, disabled = false }: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  function acceptFiles(incoming: FileList | File[]) {
    const allFiles = Array.from(incoming)
    const valid = allFiles.filter((file) => file.name.toLowerCase().endsWith('.h5'))
    const invalid = allFiles.filter((file) => !file.name.toLowerCase().endsWith('.h5'))
    if (invalid.length) onInvalidFiles?.(invalid.map((file) => file.name))
    if (valid.length) {
      const byName = new Map([...files, ...valid].map((file) => [`${file.name}:${file.size}`, file]))
      onFilesSelected(sortSliceFiles(Array.from(byName.values())))
    }
  }

  return (
    <section
      className={`upload-zone ${dragging ? 'dragging' : ''} ${disabled ? 'disabled' : ''}`}
      onDragOver={(event) => { event.preventDefault(); if (!disabled) setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault()
        setDragging(false)
        if (!disabled) acceptFiles(event.dataTransfer.files)
      }}
      aria-label="MRI slice upload area"
    >
      <input
        ref={inputRef}
        type="file"
        accept=".h5"
        multiple
        hidden
        disabled={disabled}
        onChange={(event) => {
          if (event.currentTarget.files) acceptFiles(event.currentTarget.files)
          event.currentTarget.value = ''
        }}
      />
      <div className="upload-icon"><FileUp size={28} /></div>
      <h2>Drop your MRI slices here</h2>
      <p>Choose multiple <strong>.h5</strong> files to build a consecutive slice stack.</p>
      <button className="button button-secondary" type="button" disabled={disabled} onClick={() => inputRef.current?.click()}>
        <FolderOpen size={17} /> Browse files
      </button>
      <span className="file-format">HDF5 · Multiple files supported</span>
      {files.length > 0 && (
        <div className="selected-files" onClick={(event) => event.stopPropagation()}>
          <div className="selected-files-heading">
            <strong>{files.length} slice{files.length === 1 ? '' : 's'} selected</strong>
            <button type="button" className="icon-button" disabled={disabled} onClick={() => onFilesSelected([])} aria-label="Remove all files">
              <X size={17} />
            </button>
          </div>
          <ul>
            {files.map((file) => (
              <li key={`${file.name}:${file.size}`}>
                <span>{file.name}</span>
                <small>{(file.size / 1024).toFixed(0)} KB</small>
                <button
                  type="button"
                  className="icon-button"
                  disabled={disabled}
                  aria-label={`Remove ${file.name}`}
                  onClick={() => onFilesSelected(files.filter((item) => item !== file))}
                ><X size={15} /></button>
              </li>
            ))}
          </ul>
        </div>
      )}
      {files.length === 0 && <span className="drop-hint">Only .h5 files are accepted</span>}
    </section>
  )
}
