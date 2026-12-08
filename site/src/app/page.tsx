import { PROJECT } from '@/config/project';
import { ShowcasePage } from '@/components/ShowcasePage';
import { MeridianEvalWorkbench } from '@/components/MeridianEvalWorkbench';

export default function Page() {
  return <ShowcasePage project={PROJECT} workbench={<MeridianEvalWorkbench />} />;
}
