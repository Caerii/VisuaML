import { useEffect, useRef } from 'react';
import { defaultKeymap, history, historyKeymap } from '@codemirror/commands';
import { python } from '@codemirror/lang-python';
import { bracketMatching, HighlightStyle, syntaxHighlighting } from '@codemirror/language';
import { Annotation, Compartment, EditorState, Transaction } from '@codemirror/state';
import { EditorView, highlightActiveLine, keymap, lineNumbers } from '@codemirror/view';
import { tags } from '@lezer/highlight';

const externalUpdate = Annotation.define<boolean>();

const pythonColors = HighlightStyle.define([
  { tag: [tags.keyword, tags.operatorKeyword], color: '#c9a9fb' },
  { tag: [tags.string, tags.special(tags.string)], color: '#a8dabf' },
  { tag: [tags.number, tags.bool, tags.null], color: '#f5c598' },
  { tag: tags.comment, color: '#95a9c8', fontStyle: 'italic' },
  { tag: [tags.function(tags.variableName), tags.definition(tags.variableName)], color: '#a6c9ff' },
]);

interface PythonEditorProps {
  value: string;
  label: string;
  locked: boolean;
  onChange: (value: string) => void;
  onRun: () => void;
}

export function PythonEditor({ value, label, locked, onChange, onRun }: PythonEditorProps) {
  const parent = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const config = useRef(new Compartment());
  const initial = useRef({ value, label });
  const callbacks = useRef({ onChange, onRun });

  useEffect(() => { callbacks.current = { onChange, onRun }; }, [onChange, onRun]);

  useEffect(() => {
    const editor = new EditorView({
      parent: parent.current!,
      state: EditorState.create({
        doc: initial.current.value,
        extensions: [
          EditorView.darkTheme.of(true),
          EditorView.contentAttributes.of({ 'aria-label': initial.current.label, 'aria-multiline': 'true', spellcheck: 'false', autocapitalize: 'off' }),
          EditorState.tabSize.of(4),
          lineNumbers(), history(), highlightActiveLine(), bracketMatching(), python(),
          syntaxHighlighting(pythonColors),
          config.current.of(EditorState.readOnly.of(false)),
          keymap.of([{ key: 'Shift-Enter', run: () => { callbacks.current.onRun(); return true; } }, ...defaultKeymap, ...historyKeymap]),
          EditorView.updateListener.of((update) => {
            if (update.docChanged && !update.transactions.some((change) => change.annotation(externalUpdate))) {
              callbacks.current.onChange(update.state.doc.toString());
            }
          }),
        ],
      }),
    });
    view.current = editor;
    return () => { view.current = null; editor.destroy(); };
  }, []);

  useEffect(() => {
    const editor = view.current;
    if (!editor || editor.state.doc.toString() === value) return;
    editor.dispatch({
      changes: { from: 0, to: editor.state.doc.length, insert: value },
      annotations: [externalUpdate.of(true), Transaction.addToHistory.of(false)],
    });
  }, [value]);

  useEffect(() => {
    view.current?.dispatch({ effects: config.current.reconfigure(EditorState.readOnly.of(locked)) });
  }, [locked]);

  return <div className="rn-code" ref={parent} />;
}
